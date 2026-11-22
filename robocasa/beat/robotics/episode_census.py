"""Passive episode-level failure localization from existing native step info."""
from collections import deque
from copy import deepcopy
import math


class EpisodeCensus:
    def __init__(self, revision, focus):
        self.revision=revision;self.focus=focus
        self.open={};self.groups={};self.recent=deque(maxlen=12)

    def observe(self,index,start,info,done):
        if start or index not in self.open:
            self.open[index]=dict(steps=0,near=False,contact=False,target=False,
                min_distance_m=None,goal_max=0.,replayed=bool(info.get('frontier_replayed',False)))
        row=self.open[index];row['steps']+=1
        metrics=info.get('metrics',{});diagnostics=info.get('diagnostics',{})
        distance=diagnostics.get('distance_m')
        if distance is not None and math.isfinite(float(distance)):
            distance=float(distance)
            row['min_distance_m']=distance if row['min_distance_m'] is None else min(distance,row['min_distance_m'])
            row['near'] |= distance<=.10
        goal=float(metrics.get('goal',0.))
        row['goal_max']=max(row['goal_max'],goal)
        row['target'] |= goal>=.95
        row['contact'] |= float(metrics.get('contact',0.))>0
        if not done:return
        success=bool(info.get('episode_success',info.get('is_success',False)))
        group='replayed' if row['replayed'] else 'fresh_root' if self.focus=='root' else 'fresh_non_root_focus'
        aggregate=self.groups.setdefault(group,dict(completed_episodes=0,native_successes=0,
            episodes_ever_within_010m=0,episodes_ever_contact=0,episodes_ever_target_state=0,
            episodes_target_state_at_end=0,total_episode_steps=0,
            outcome_counts=dict(native_success=0,no_near_approach=0,near_without_target_state=0,target_state_without_native_success=0)))
        aggregate['completed_episodes']+=1;aggregate['native_successes']+=int(success)
        aggregate['episodes_ever_within_010m']+=int(row['near'])
        aggregate['episodes_ever_contact']+=int(row['contact'])
        aggregate['episodes_ever_target_state']+=int(row['target'])
        aggregate['episodes_target_state_at_end']+=int(goal>=.95)
        aggregate['total_episode_steps']+=row['steps']
        category=('native_success' if success else 'target_state_without_native_success' if row['target']
            else 'near_without_target_state' if row['near'] else 'no_near_approach')
        aggregate['outcome_counts'][category]+=1
        self.recent.append(dict(group=group,outcome=category,native_success=success,
            steps=row['steps'],ever_near=row['near'],ever_contact=row['contact'],
            ever_target_state=row['target'],goal_at_end=goal,goal_max=row['goal_max'],
            min_distance_m=row['min_distance_m']))
        del self.open[index]

    def evidence(self):
        return dict(revision=self.revision,focus=self.focus,groups=deepcopy(self.groups),
            open_episodes=len(self.open),recent_completed=list(self.recent),
            definition='Completed training episodes since this context started; fresh root, replay and non-root focus are separate. Near means the existing gripper-target distance was at most 0.10 m at an executed step. Target-state exposure means the existing bounded goal metric reached 0.95, NOT native success. Contact records any existing contact metric >0. Mutually exclusive outcomes first count native success, then failures with target-state exposure, then near approach without target, then no near approach. Brief successful contacts need not have high time-average occupancy. Counts exclude unfinished episodes and episodes interrupted by a curriculum/focus reset; no additional actions, RNG draws, sensors or environment calls.')
