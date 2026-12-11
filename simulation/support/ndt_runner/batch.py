from contextlib import contextmanager
import os
import docker

@contextmanager
def Daemon(batch):
    """Use the operator's running lab engine; verify idle state in the runner."""
    expected = os.environ.get("LAB_DOCKER_ROOT")
    if not expected or docker.from_env().info()["DockerRootDir"] != expected:
        raise RuntimeError("Set LAB_DOCKER_ROOT to the data root of your dedicated lab Docker engine")
    yield

def assert_idle():
    import docker
    from nika.utils.session_store import SessionStore

    containers = docker.from_env().containers.list(all=True)
    sessions = SessionStore().list_running_sessions()
    if containers or sessions:
        raise RuntimeError(
            "Dedicated engine is not idle; unrelated resources will be preserved: "
            + repr(
                {
                    "containers": [c.name for c in containers],
                    "sessions": [s["session_id"] for s in sessions],
                }
            )
        )
