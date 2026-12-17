"""Worker agent: executes the tasks the coordinator puts in this VM's queue.

One task at a time. For each task:
  read   download the outputs of remote predecessors from storage, in parallel
         (outputs of predecessors on this VM are already in the local work dir)
  exec   `docker run` the task image; inputs mounted at /eposs/in/<pred>,
         output dir at /eposs/out
  write  upload the output dir, only if the coordinator says that some
         successor runs on another VM
then report the per-phase timestamps (wall clock, chrony-synced) and
durations (CLOCK_MONOTONIC_RAW, which chrony's slewing does not affect) as a
task_done event. Before a run ("prepare") the agent waits until chrony's
pending correction is small, since a just-started VM's clock is first slewed
by up to 8% and its wall timestamps are off meanwhile.

Configuration (environment; on EC2 from /etc/eposs/worker.env):
  EPOSS_VM_ID, EPOSS_VM_TYPE     identity (must match the plan's VM ids)
  EPOSS_REDIS_URL                or EPOSS_COORDINATOR_HOST (port 6379)
  EPOSS_WORK_DIR                 local work dir (default /var/lib/eposs/work)
  EPOSS_DOCKER                   container CLI (default docker; podman works)
  EPOSS_MOUNT_LABEL              e.g. "z" for SELinux hosts (local podman)
  EPOSS_DOCKER_NETWORK           default "host"
  EPOSS_VCPUS                    default: os.cpu_count()
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import redis

from . import protocol as P
from . import storage

log = logging.getLogger("eposs.agent")

TAIL_CHARS = 8000  # Track B training tasks print every trial
CLOCK_SYNC_MAX_CORRECTION_S = 0.002
CLOCK_SYNC_TRIES = 90  # one per second

_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)


def mono() -> float:
    """Monotonic seconds at the hardware rate (not slewed by NTP)."""
    return time.clock_gettime(_RAW) if _RAW is not None else time.monotonic()


def wait_clock_sync() -> Dict[str, Any]:
    """Wait until chrony's remaining correction is below the threshold.

    Returns what was observed (or that chrony is not there, off EC2)."""
    if not shutil.which("chronyc"):
        return {"chrony": False}
    t = mono()
    p = subprocess.run(["chronyc", "waitsync", str(CLOCK_SYNC_TRIES),
                        str(CLOCK_SYNC_MAX_CORRECTION_S), "0", "1"],
                       capture_output=True, text=True)
    info: Dict[str, Any] = {"chrony": True, "synced": p.returncode == 0,
                            "wait_s": round(mono() - t, 3)}
    q = subprocess.run(["chronyc", "-c", "tracking"], capture_output=True, text=True)
    f = q.stdout.strip().split(",")
    if q.returncode == 0 and len(f) > 6:
        # CSV: ref id, ref name, stratum, ref time, system time offset (s), last offset, rms offset, ...
        info.update(system_offset_s=float(f[4]), last_offset_s=float(f[5]), rms_offset_s=float(f[6]))
    return info


def _imds(path: str) -> Optional[str]:
    """Read an EC2 instance metadata item (IMDSv2); None off EC2."""
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        req = urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
                                     headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except Exception:
        return None


class TaskError(Exception):
    def __init__(self, phase: str, message: str):
        super().__init__(message)
        self.phase = phase


class Agent:
    def __init__(self, env: Dict[str, str]):
        self.vm_id = env["EPOSS_VM_ID"]
        self.vm_type = env.get("EPOSS_VM_TYPE", "")
        url = env.get("EPOSS_REDIS_URL") or f"redis://{env['EPOSS_COORDINATOR_HOST']}:6379/0"
        self.r = redis.Redis.from_url(url, socket_timeout=30, socket_connect_timeout=5,
                                      health_check_interval=15)
        self.work = Path(env.get("EPOSS_WORK_DIR", "/var/lib/eposs/work"))
        self.docker = env.get("EPOSS_DOCKER", "docker")
        label = env.get("EPOSS_MOUNT_LABEL", "")
        self.mount_opt = f",{label}" if label else ""
        self.network = env.get("EPOSS_DOCKER_NETWORK", "host")
        self.vcpus = int(env.get("EPOSS_VCPUS") or os.cpu_count() or 1)
        self.region = env.get("AWS_REGION", "")
        self.stop = threading.Event()
        self.code_id = ""
        try:
            self.code_id = Path("/opt/eposs/code.id").read_text().strip()
        except OSError:
            pass

    # --- registration and heartbeat -------------------------------------

    def register(self) -> None:
        info = {
            "vm_id": self.vm_id,
            "vm_type": self.vm_type,
            "vcpus": self.vcpus,
            "hostname": socket.gethostname(),
            "instance_id": _imds("instance-id") or "",
            "instance_type": _imds("instance-type") or "",
            "code_id": self.code_id,
            "started_at": time.time(),
            "state": "idle",
            "current": "",
        }
        if info["instance_type"] and self.vm_type and info["instance_type"] != self.vm_type:
            log.warning("instance type %s differs from EPOSS_VM_TYPE %s",
                        info["instance_type"], self.vm_type)
        pipe = self.r.pipeline()
        pipe.delete(P.agent_key(self.vm_id))
        pipe.hset(P.agent_key(self.vm_id), mapping={k: str(v) for k, v in info.items()})
        pipe.sadd(P.AGENTS_SET, self.vm_id)
        pipe.set(P.alive_key(self.vm_id), str(time.time()), ex=P.ALIVE_TTL_S)
        pipe.execute()
        log.info("registered %s (%s, %d vCPUs, instance %s)", self.vm_id, self.vm_type,
                 self.vcpus, info["instance_id"] or "-")

    def _heartbeat(self) -> None:
        while not self.stop.wait(P.HEARTBEAT_S):
            try:
                self.r.set(P.alive_key(self.vm_id), str(time.time()), ex=P.ALIVE_TTL_S)
            except redis.RedisError as e:
                log.warning("heartbeat failed: %s", e)

    def _state(self, state: str, current: str = "") -> None:
        self.r.hset(P.agent_key(self.vm_id), mapping={"state": state, "current": current})

    def _emit(self, stream: str, event: Dict[str, Any]) -> None:
        event.setdefault("vm", self.vm_id)
        event.setdefault("t_emit", time.time())
        self.r.xadd(stream, {"data": P.dumps(event)})

    # --- main loop -------------------------------------------------------

    def serve(self) -> None:
        self.register()
        threading.Thread(target=self._heartbeat, daemon=True).start()
        q = P.queue_key(self.vm_id)
        while not self.stop.is_set():
            try:
                item = self.r.blpop([q], timeout=2)
            except redis.RedisError as e:
                log.warning("redis error: %s; retrying", e)
                time.sleep(2)
                continue
            if item is None:
                continue
            received = time.time()
            try:
                msg = P.loads(item[1])
                kind = msg.get("kind")
                if kind == "task":
                    self.handle_task(msg, received)
                elif kind == "prepare":
                    self.handle_prepare(msg)
                elif kind == "cleanup":
                    self.handle_cleanup(msg)
                else:
                    log.error("unknown message kind %r", kind)
            except Exception:
                log.exception("failed to handle message")
                try:
                    self._state("idle")
                except redis.RedisError:
                    pass

    # --- handlers ----------------------------------------------------------

    def _run_dir(self, run_id: str) -> Path:
        return self.work / run_id

    def handle_prepare(self, msg: Dict[str, Any]) -> None:
        run_id, stream = msg["run_id"], msg["events"]
        self._state("busy", f"prepare:{run_id}")
        pulls: Dict[str, float] = {}
        try:
            clock = wait_clock_sync()
            if clock.get("chrony") and not clock.get("synced"):
                log.warning("clock not synced within %d s: %s", CLOCK_SYNC_TRIES, clock)
            self._run_dir(run_id).mkdir(parents=True, exist_ok=True)
            for image in msg.get("images", []):
                t = mono()
                p = subprocess.run([self.docker, "pull", "-q", image],
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    # Not in a registry (e.g. a locally built test image)?
                    q = subprocess.run([self.docker, "image", "inspect", image],
                                       capture_output=True, text=True)
                    if q.returncode != 0:
                        raise RuntimeError(f"cannot pull {image}: {p.stderr.strip()[-500:]}")
                pulls[image] = mono() - t
            self._emit(stream, {"kind": "prepared", "run_id": run_id, "pull_s": pulls,
                                "clock": clock,
                                "vcpus": self.vcpus, "vm_type": self.vm_type,
                                "code_id": self.code_id})
        except Exception as e:
            self._emit(stream, {"kind": "prepare_failed", "run_id": run_id, "error": str(e)})
        finally:
            self._state("idle")

    def handle_cleanup(self, msg: Dict[str, Any]) -> None:
        run_id = msg["run_id"]
        shutil.rmtree(self._run_dir(run_id), ignore_errors=True)
        self._emit(msg["events"], {"kind": "cleaned", "run_id": run_id})

    def handle_task(self, msg: Dict[str, Any], received: float) -> None:
        run_id, tid, stream = msg["run_id"], msg["task_id"], msg["events"]
        self._state("busy", f"{run_id}/{tid}")
        m0 = mono()
        t: Dict[str, float] = {"received": received}
        d: Dict[str, float] = {}
        ev: Dict[str, Any] = {"run_id": run_id, "task_id": tid}
        phase = "setup"
        try:
            run_dir = self._run_dir(run_id)
            task_dir = run_dir / tid
            out_dir = task_dir / "out"
            shutil.rmtree(task_dir, ignore_errors=True)
            out_dir.mkdir(parents=True)

            # read
            phase = "read"
            mounts: List[str] = []
            remote = []
            for inp in msg.get("inputs", []):
                if inp["local"]:
                    src = run_dir / inp["task"] / "out"
                    if not src.is_dir():
                        raise TaskError("read", f"local input {inp['task']} missing at {src}")
                else:
                    src = task_dir / "in" / inp["task"]
                    remote.append((inp["uri"], src))
                mounts += ["-v", f"{src}:/eposs/in/{inp['task']}:ro{self.mount_opt}"]
            t["read_start"] = time.time()
            m = mono()
            nfiles, nbytes = storage.download_dirs(remote) if remote else (0, 0)
            d["read_s"] = mono() - m
            t["read_end"] = time.time()
            ev.update(read_files=nfiles, read_bytes=nbytes,
                      remote_inputs=[i["task"] for i in msg.get("inputs", []) if not i["local"]],
                      local_inputs=[i["task"] for i in msg.get("inputs", []) if i["local"]])

            # exec
            phase = "exec"
            env = {
                "EPOSS_RUN_ID": run_id,
                "EPOSS_TASK_ID": tid,
                "EPOSS_VM_ID": self.vm_id,
                "EPOSS_VM_TYPE": self.vm_type,
                "EPOSS_VCPUS": str(self.vcpus),
                "EPOSS_INPUTS": ",".join(i["task"] for i in msg.get("inputs", [])),
                "EPOSS_IN": "/eposs/in",
                "EPOSS_OUT": "/eposs/out",
            }
            if self.region:
                env["AWS_REGION"] = env["AWS_DEFAULT_REGION"] = self.region
            env.update(msg.get("env", {}))
            cmd = [self.docker, "run", "--rm", "--name", f"eposs-{run_id}-{tid}",
                   "--network", self.network]
            for k, v in env.items():
                cmd += ["-e", f"{k}={v}"]
            cmd += mounts + ["-v", f"{out_dir}:/eposs/out:rw{self.mount_opt}"]
            cmd += [msg["image"]] + list(msg.get("args", []))
            t["exec_start"] = time.time()
            m = mono()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=float(msg.get("timeout_s", 3600)))
            except subprocess.TimeoutExpired:
                subprocess.run([self.docker, "rm", "-f", f"eposs-{run_id}-{tid}"],
                               capture_output=True)
                raise TaskError("exec", f"timeout after {msg.get('timeout_s')} s")
            d["exec_s"] = mono() - m
            t["exec_end"] = time.time()
            (task_dir / "stdout.txt").write_text(p.stdout)
            (task_dir / "stderr.txt").write_text(p.stderr)
            ev.update(exit_code=p.returncode, stdout_tail=p.stdout[-TAIL_CHARS:])
            if p.returncode != 0:
                ev["stderr_tail"] = p.stderr[-TAIL_CHARS:]
                raise TaskError("exec", f"exit code {p.returncode}")

            # write
            phase = "write"
            t["write_start"] = time.time()
            m = mono()
            upload = msg.get("upload_to")
            nfiles, nbytes = storage.upload_dir(out_dir, upload) if upload else (0, 0)
            d["write_s"] = mono() - m
            t["write_end"] = time.time()
            ev.update(uploaded=bool(upload), write_files=nfiles, write_bytes=nbytes,
                      output_bytes=sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()))

            t["done"] = time.time()
            d["total_s"] = mono() - m0
            ev.update(kind="task_done", t=t, d=d)
        except Exception as e:
            t["failed"] = time.time()
            ev.update(kind="task_failed", t=t, d=d, error=str(e),
                      phase=getattr(e, "phase", phase))
            log.error("task %s/%s failed in %s: %s", run_id, tid, ev["phase"], e)
        self._emit(stream, ev)
        self._state("idle")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    agent = Agent(dict(os.environ))
    signal.signal(signal.SIGTERM, lambda *_: agent.stop.set())
    signal.signal(signal.SIGINT, lambda *_: agent.stop.set())
    agent.serve()


if __name__ == "__main__":
    main()
