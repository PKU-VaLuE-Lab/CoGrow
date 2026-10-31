"""Clear abandoned MineStudio reset slots before starting evaluation workers."""

import json
import os
from pathlib import Path
import time

from .supervise_recent_baselines import user_minecraft_pids


def clear_stale_reset_requests():
    cutoff = time.time()
    minecraft = user_minecraft_pids()
    if minecraft:
        return {'reset_cleanup_skipped': 'live Minecraft processes', 'pids': minecraft}
    from minestudio.simulator.minerl.env import database_manager as dm

    assert Path(dm.DATABASE_DIR).stat().st_uid == os.getuid()
    with dm.resetting_lock:
        owners = {getattr(dm.database.get(uuid), 'parent_pid', -1)
                  for uuid in dm.database.get('instance_list', [])}
        daemon = dm.database.get('daemon')
        if daemon:
            owners.add(daemon[1])
        live = sorted(pid for pid in owners if pid > 0 and Path('/proc', str(pid)).exists())
        if live:
            return {'reset_cleanup_skipped': 'live MineStudio instance/daemon owner', 'pids': live}
        # No worker has been created for this launch, and recorded owners are
        # dead. Preserve any slot admitted after this cleanup began.
        current = dm.database.get('resetting_list', [])
        stale = [uuid for uuid in current
                 if dm.database.get((uuid, 'resetting_request_time'), 0) < cutoff]
        for uuid in stale:
            dm.database.delete((uuid, 'resetting_request_time'))
        dm.database['resetting_list'] = [uuid for uuid in current if uuid not in stale]
    return {'removed_stale_reset_requests': stale, 'database': dm.DATABASE_DIR}


if __name__ == '__main__':
    print(json.dumps(clear_stale_reset_requests()), flush=True)
