"""Redis keys and messages shared by the coordinator and the agents.

Keys
  eposs:agents              set of VM ids that ever registered
  eposs:agent:<vm>          hash: agent info and state (idle/busy)
  eposs:alive:<vm>          heartbeat, expires ALIVE_TTL_S after the last beat
  eposs:queue:<vm>          list: messages for the agent of <vm> (BLPOP)
  eposs:events:<run>        stream: events of one run, written by the agents

Messages to an agent (JSON in its queue), field "kind":
  prepare   pull the images of a run and create its work dir
  task      execute one task (read inputs, run container, upload outputs)
  cleanup   delete the work dir of a run

Events from an agent (stream entries, field "data" = JSON), field "kind":
  prepared / prepare_failed, task_done / task_failed, cleaned
"""
from __future__ import annotations

import json
from typing import Any

PREFIX = "eposs"
AGENTS_SET = f"{PREFIX}:agents"

HEARTBEAT_S = 2.0
ALIVE_TTL_S = 10


def agent_key(vm_id: str) -> str:
    return f"{PREFIX}:agent:{vm_id}"


def alive_key(vm_id: str) -> str:
    return f"{PREFIX}:alive:{vm_id}"


def queue_key(vm_id: str) -> str:
    return f"{PREFIX}:queue:{vm_id}"


def events_key(run_id: str) -> str:
    return f"{PREFIX}:events:{run_id}"


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True)


def loads(data: Any) -> Any:
    if isinstance(data, bytes):
        data = data.decode()
    return json.loads(data)
