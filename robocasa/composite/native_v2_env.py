"""Shared state features for native composite tasks; no scripted robot actions.

Uses RoboCasa Fixture.get_joint_state / door_joint_names and RoboSuite's
_check_grasp and check_contact. The native reset, action space and final
success predicate remain those of CompositeEnv.
"""
from copy import deepcopy
import inspect
import numpy as np

from composite_env import CompositeEnv, TASKS

REWARD_KEYS = frozenset((
    'reach1', 'place1', 'reach2', 'place2', 'finish',
    'fine1', 'fine2', 'contact1', 'contact2', 'grasp1', 'grasp2',
    'lift1', 'lift2', 'carry1', 'carry2', 'handle_reach', 'door_close', 'release',
))
HANDOFF_KEYS = frozenset((
    'done1', 'done2', 'success', 'grasped1', 'grasped2',
    'lifted1', 'lifted2', 'objects_done', 'cab_closed',
))


def root_spec():
    return [dict(until='success', weights=dict(
        reach1=.08, fine1=.08, contact1=.06, grasp1=.08, lift1=.07,
        carry1=.10, place1=.10, reach2=.05, grasp2=.05, carry2=.06,
        place2=.07, handle_reach=.04, door_close=.06, release=.03, finish=.07))]


def _object_leaf(index, until):
    return dict(until=until, weights={
        f'reach{index}':.10, f'fine{index}':.10, f'contact{index}':.10,
        f'grasp{index}':.15, f'lift{index}':.15, f'carry{index}':.15,
        f'place{index}':.25})


def strong_spec(task):
    """Keep a useful fixed task prior; expose the same feature library to both arms."""
    if task == 'PrepareCoffee':
        return [_object_leaf(1, 'done1'),
                dict(until='done2', weights=dict(reach2=.35, place2=.65)),
                dict(until='success', weights=dict(release=.4, finish=.6))]
    leaves = [_object_leaf(1, 'done1'), _object_leaf(2, 'done2')]
    if task == 'ArrangeTea':
        leaves.reverse()  # Native language order: kettle, mug, cabinet.
    leaves.append(dict(until='success', weights=dict(
        handle_reach=.20, door_close=.50, release=.15, finish=.15)))
    return leaves


class NativeV2Env(CompositeEnv):
    def __init__(self, task, spec=None, seed=0):
        self._new_native_reset = True
        self._initial_heights = {}
        self._handle_ids = []
        super().__init__(task, spec or root_spec(), seed)

    def reset(self, seed=None, options=None):
        self._new_native_reset = True
        return super().reset(seed=seed, options=options)

    def geometry(self):
        eef, obj, target, second, destination = super().geometry()
        if self.task == 'PrepareToast':
            # Counter.pos is the fixture center, not its support surface.
            destination = np.array(self.native.counter.pos, dtype=float)
            destination[2] += self.native.counter.size[2] / 2
            destination[2] -= self.native.objects['obj2'].bottom_offset[2]
        return eef, obj, target, second, destination

    def _record_reset_geometry(self):
        n = self.native
        self._initial_heights = {name:float(self.position(name)[2])
                                 for name in ('obj', 'obj2') if name in n.objects}
        self._handle_ids = []
        # These properties are defined by SingleCabinet, HingeCabinet and Drawer.
        # OpenCabinet has no movable doors or handles and needs no closure action.
        for side, attribute in (('left', 'left_handle_name'),
                                ('right', 'right_handle_name'), ('door', 'handle_name')):
            name = getattr(n.cab, attribute, None)
            if name is None:
                continue
            try:
                geom_id = n.sim.model.geom_name2id(name)
            except (ValueError, KeyError):
                continue
            if geom_id >= 0:
                self._handle_ids.append((side, geom_id))
        self._new_native_reset = False

    def _door_geometry(self):
        n = self.native
        joint_names = list(n.cab.door_joint_names)
        openings = n.cab.get_joint_state(n, joint_names)
        openings = {k:float(np.clip(v, 0, 1)) for k,v in openings.items()}
        closed = float(n.cab.is_closed(env=n))
        progress = 1-float(np.mean(list(openings.values()))) if openings else 1.
        points = []
        for side, geom_id in self._handle_ids:
            relevant = [v for key,v in openings.items() if side in key.lower()]
            is_open = max(relevant or list(openings.values()) or [0.]) > .005
            if is_open:
                points.append(np.array(n.sim.data.geom_xpos[geom_id]))
        return closed, progress, points, list(openings.values())

    def measure(self):
        if self._new_native_reset:
            self._record_reset_geometry()
        metrics = super().measure()
        n = self.native
        eef, obj, target, second, destination = self.geometry()
        gripper = n.robots[0].gripper['right']
        pads = [gripper.important_geoms[key]
                for key in ('left_fingerpad', 'right_fingerpad')]
        for index, name, position, goal in (
            (1, 'obj', obj, target), (2, 'obj2', second, destination)):
            if name not in n.objects:  # Coffee's second stage is a button, not a pick.
                contact = grasp = lift = fine = carry = 0.
            else:
                model = n.objects[name]
                contact = float(np.mean([n.check_contact(pad, model.contact_geoms)
                                         for pad in pads]))
                grasp = float(n._check_grasp(gripper, model))
                height = np.clip((position[2]-self._initial_heights[name])/.12, 0, 1)
                lift = float(grasp*height)
                fine = float(np.exp(-np.linalg.norm(eef-position)/.08))
                carry = float(grasp*np.exp(-np.linalg.norm(position-goal)/.3))
            done = metrics[f'done{index}'] if name in n.objects else 0.
            # Completion retains the potential so correct placement/release is
            # not penalized merely because the gripper stops holding the object.
            metrics.update({f'fine{index}':max(done, fine),
                            f'contact{index}':max(done, contact),
                            f'grasp{index}':max(done, grasp),
                            f'lift{index}':max(done, lift),
                            f'carry{index}':max(done, carry),
                            f'grasped{index}':float(bool(done or grasp)),
                            f'lifted{index}':float(bool(done or lift >= .5))})
        closed, progress, handles, openings = self._door_geometry()
        metrics['cab_closed'] = closed
        metrics['door_close'] = progress
        metrics['handle_reach'] = (1. if closed else
            max((float(np.exp(-np.linalg.norm(eef-p)/.15)) for p in handles), default=0.))
        metrics['objects_done'] = float(bool(metrics['done1'] and metrics['done2']))
        # This is shaping only; the native task still decides the release distance.
        clearance = np.clip(np.linalg.norm(eef-obj)/.25, 0, 1)
        if self.task == 'PrepareCoffee':
            clearance = min(clearance, np.clip(np.linalg.norm(eef-second)/.25, 0, 1))
        metrics['release'] = float(metrics['objects_done']*clearance)
        if self.task != 'PrepareCoffee':
            metrics['finish'] = progress
        return metrics

    def state(self):
        base = super().state()  # Includes every metric identically for all methods.
        n = self.native
        eef = self.geometry()[0]
        _, _, handles, openings = self._door_geometry()
        handles = sorted(handles, key=lambda p:np.linalg.norm(p-eef))[:2]
        handle_vectors = [p-eef for p in handles]
        handle_vectors += [np.zeros(3)]*(2-len(handle_vectors))
        quats = [np.array(n.sim.data.body_xquat[n.obj_body_id[name]])
                 if name in n.obj_body_id else np.zeros(4) for name in ('obj','obj2')]
        extra = np.concatenate(handle_vectors+quats+[
            np.array((openings+[0.,0.])[:2]), np.array([len(handles)/2])])
        return np.clip(np.concatenate([base, extra]), -10, 10).astype(np.float32)

    def step(self, action):
        before = self.metrics
        leaf = self.spec[self.phase]
        self.obs, native_reward, done, info = self.native.step(action)
        self.steps += 1
        self.metrics = self.measure()
        success = bool(self.metrics['success'])
        potential = lambda m:sum(w*m[key] for key,w in leaf['weights'].items())
        reward = float(native_reward)+2*(potential(self.metrics)-potential(before))
        old_phase = self.phase
        # Sequential handoffs persist within an episode. A grasp/lift milestone
        # may cease after successful placement; that must not rewind the tree.
        while self.phase < len(self.spec)-1 and self.metrics[self.spec[self.phase]['until']] >= 1:
            self.phase += 1
        return self.observation(), reward, success, bool(done or self.steps >= self.horizon) and not success, dict(
            is_success=success, phase_id=old_phase, metrics=self.metrics)

    def prior(self):
        prior = super().prior()
        prior.update(feature_version='native_v2', reward_keys=sorted(REWARD_KEYS),
                     handoff_keys=sorted(HANDOFF_KEYS),
                     helper_source=inspect.getsource(type(self)),
                     shared_features_and_metrics_for_all_methods=True,
                     phase_routing='forward-only within native episode',
                     lift_reference='object body height at the current native reset',
                     no_action_scripts=True)
        return prior
