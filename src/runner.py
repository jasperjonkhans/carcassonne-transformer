"""Asynchronous local and Modal execution for synchronous Python callables."""

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
import math
import multiprocessing
import traceback
from typing import Any

import cloudpickle
import modal


def _execute_local(payload: bytes) -> bytes:
    func, kwargs = cloudpickle.loads(payload)
    # Serialize results and errors too: notebook-defined objects cannot use plain pickle.
    try:
        return cloudpickle.dumps((True, func(**kwargs)))
    except Exception as exc:
        exc.add_note("Local worker traceback:\n" + traceback.format_exc())
        return cloudpickle.dumps((False, exc))


class LocalJob:
    """A process-local handle; it cannot be reattached after restarting Python."""

    id = None

    def __init__(self, future: Future):
        self._future = future

    def result(self, timeout: float | None = None) -> Any:
        """Wait for the result. A wait timeout does not stop the job."""
        succeeded, value = cloudpickle.loads(self._future.result(timeout=timeout))
        if not succeeded:
            raise value
        return value


class ModalJob:
    """A durable remote handle. Save id to retrieve the result in another session."""

    def __init__(self, call: modal.FunctionCall):
        self._call = call

    @property
    def id(self) -> str:
        return self._call.object_id

    def result(self, timeout: float | None = None) -> Any:
        """Wait for the result. A wait timeout does not stop the remote job."""
        return self._call.get(timeout=timeout)


class LocalBackend:
    def __init__(self):
        self._executor = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )

    def submit(self, func: Callable, kwargs: dict) -> LocalJob:
        payload = cloudpickle.dumps((func, kwargs))
        return LocalJob(self._executor.submit(_execute_local, payload))

    def close(self) -> None:
        self._executor.shutdown(wait=True)


class ModalBackend:
    def __init__(
        self, *, app_name, image, gpu, cpu, memory_mb, timeout, volumes
    ):
        if not isinstance(app_name, str) or not app_name.strip():
            raise ValueError("Modal requires a non-empty app_name")
        if not isinstance(image, modal.Image):
            raise ValueError("Modal requires an explicit modal.Image")
        if type(timeout) is not int or not 1 <= timeout <= 86400:
            raise ValueError("Modal requires timeout as an integer from 1 to 86400 seconds")
        if gpu is not None and (not isinstance(gpu, str) or not gpu.strip()):
            raise ValueError("gpu must be a non-empty GPU type string")
        if cpu is not None and (
            type(cpu) not in (int, float) or not math.isfinite(cpu) or cpu <= 0
        ):
            raise ValueError("cpu must be a positive, finite number of physical cores")
        if memory_mb is not None and (type(memory_mb) is not int or memory_mb <= 0):
            raise ValueError("memory_mb must be a positive integer")
        if volumes is not None and not isinstance(volumes, Mapping):
            raise TypeError("volumes must be a mapping of mount paths to modal.Volume objects")
        mounted_volumes = dict(volumes) if volumes is not None else {}
        for path, volume in mounted_volumes.items():
            if not isinstance(path, str) or not path.startswith("/") or path == "/":
                raise ValueError("Volume mount paths must be absolute, non-root paths")
            if not isinstance(volume, modal.Volume):
                raise TypeError("Volume mounts must reference modal.Volume objects")

        # A nested, serialized dispatcher needs no import of runner on the worker.
        def execute(func, kwargs):
            for volume in mounted_volumes.values():
                volume.reload()
            value = func(**kwargs)
            for volume in mounted_volumes.values():
                volume.commit()
            return value

        self._app = modal.App(app_name)
        self._function = self._app.function(
            name="execute",
            image=image,
            gpu=gpu,
            cpu=cpu,
            memory=memory_mb,
            timeout=timeout,
            volumes=mounted_volumes,
            serialized=True,
            include_source=False,
            retries=0,
            min_containers=0,
            buffer_containers=0,
        )(execute)
        self._deployed = False

    def submit(self, func: Callable, kwargs: dict) -> ModalJob:
        if not self._deployed:
            self._app.deploy()
            self._deployed = True
        return ModalJob(self._function.spawn(func, kwargs))

    def close(self) -> None:
        """Leave the deployed App and submitted jobs running independently."""


class Runner:
    """Submit notebook functions or module functions through one execution API.

    Modal requires app_name, image, and a per-job execution timeout. Other remote
    resources use Modal defaults when omitted. Local execution uses one background
    process and the current Python environment; remote-only options are rejected.
    """

    def __init__(
        self,
        backend: str = "local",
        *,
        app_name: str | None = None,
        image: modal.Image | None = None,
        gpu: str | None = None,
        cpu: float | None = None,
        memory_mb: int | None = None,
        timeout: int | None = None,
        volumes: Mapping[str, modal.Volume] | None = None,
    ):
        if backend == "local":
            if any(value is not None for value in (
                app_name, image, gpu, cpu, memory_mb, timeout, volumes
            )):
                raise ValueError("Local execution does not accept Modal resource options")
            self.backend = LocalBackend()
        elif backend == "modal":
            self.backend = ModalBackend(
                app_name=app_name,
                image=image,
                gpu=gpu,
                cpu=cpu,
                memory_mb=memory_mb,
                timeout=timeout,
                volumes=volumes,
            )
        else:
            raise ValueError(f"Unknown backend: {backend!r}; expected 'local' or 'modal'")
        self._closed = False

    def submit(
        self, func: Callable, kwargs: Mapping[str, Any] | None = None
    ) -> LocalJob | ModalJob:
        """Submit a callable. Modal builds/deploys the App on the first submission."""
        if self._closed:
            raise RuntimeError("Runner is closed")
        if not callable(func):
            raise TypeError("func must be callable")
        if kwargs is not None and not isinstance(kwargs, Mapping):
            raise TypeError("kwargs must be a mapping or None")
        arguments = dict(kwargs) if kwargs is not None else {}
        if any(not isinstance(key, str) for key in arguments):
            raise TypeError("kwargs keys must be strings")
        return self.backend.submit(func, arguments)

    @staticmethod
    def get_job(job_id: str) -> ModalJob:
        """Reconnect to a Modal job without reconstructing or redeploying a Runner."""
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job_id must be a non-empty Modal job ID")
        return ModalJob(modal.FunctionCall.from_id(job_id))

    def close(self) -> None:
        """Wait for local jobs; leave remote jobs and their deployed App running."""
        if not self._closed:
            self.backend.close()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Runner is closed")
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        self.close()
