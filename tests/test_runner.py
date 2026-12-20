import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cloudpickle
import modal

from src.runner import Runner


class LocalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.runner = Runner()
        self.addCleanup(self.runner.close)

    def test_lambda_runs_in_a_background_process(self):
        job = self.runner.submit(lambda: os.getpid())
        self.assertNotEqual(job.result(timeout=10), os.getpid())
        self.assertIsNone(job.id)

    def test_closure_and_keyword_arguments(self):
        offset = 7
        kwargs = {"value": 5}
        job = self.runner.submit(lambda value: value + offset, kwargs=kwargs)
        kwargs["value"] = 100
        self.assertEqual(job.result(timeout=10), 12)
        self.assertEqual(job.result(timeout=0), 12)

    def test_notebook_defined_function_and_return_value(self):
        namespace = {"__name__": "__main__"}
        exec(
            "class Metric:\n"
            "    def __init__(self, value): self.value = value\n"
            "def train(): return Metric(42)\n",
            namespace,
        )
        result = self.runner.submit(namespace["train"]).result(timeout=10)
        self.assertEqual(result.value, 42)

    def test_notebook_defined_error_is_propagated(self):
        namespace = {"__name__": "__main__"}
        exec(
            "class TrainingError(Exception): pass\n"
            "def train(): raise TrainingError('training failed')\n",
            namespace,
        )
        with self.assertRaisesRegex(Exception, "training failed") as caught:
            self.runner.submit(namespace["train"]).result(timeout=10)
        self.assertEqual(type(caught.exception).__name__, "TrainingError")
        self.assertIn("Local worker traceback", caught.exception.__notes__[0])

    def test_wait_timeout_does_not_stop_the_job(self):
        with tempfile.TemporaryDirectory() as directory:
            gate = Path(directory) / "continue"

            def wait_for_gate():
                deadline = time.monotonic() + 10
                while not gate.exists():
                    if time.monotonic() > deadline:
                        raise RuntimeError("Test did not release worker")
                    time.sleep(0.01)
                return 42

            job = self.runner.submit(wait_for_gate)
            try:
                with self.assertRaises(TimeoutError):
                    job.result(timeout=0)
            finally:
                gate.touch()
            self.assertEqual(job.result(timeout=10), 42)

    def test_close_waits_and_prevents_further_submission(self):
        job = self.runner.submit(lambda: 42)
        self.runner.close()
        self.runner.close()
        self.assertEqual(job.result(timeout=0), 42)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.runner.submit(lambda: 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with self.runner:
                pass

    def test_context_manager(self):
        with Runner() as runner:
            job = runner.submit(lambda: "done")
        self.assertEqual(job.result(timeout=0), "done")

    def test_invalid_submissions(self):
        for func, kwargs in [(None, None), (lambda: 1, []), (lambda: 1, {1: 2})]:
            with self.subTest(func=func, kwargs=kwargs), self.assertRaises(TypeError):
                self.runner.submit(func, kwargs=kwargs)


class ModalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.image = modal.Image.debian_slim(python_version="3.14")
        self.app = Mock()
        self.function = Mock()
        self.call = Mock(object_id="fc-example")
        self.function.spawn.return_value = self.call
        self.app.function.return_value.side_effect = self.register
        patcher = patch("src.runner.modal.App", return_value=self.app)
        patcher.start()
        self.addCleanup(patcher.stop)

    def register(self, worker):
        self.worker = worker
        return self.function

    def make_runner(self, **overrides):
        options = dict(
            app_name="research-test", image=self.image, timeout=3600,
            gpu="A10", cpu=4, memory_mb=16384,
        )
        options.update(overrides)
        return Runner("modal", **options)

    def test_resource_profile_and_lazy_durable_deployment(self):
        volume = Mock(spec=modal.Volume)
        runner = self.make_runner(volumes={"/datasets": volume})
        self.app.deploy.assert_not_called()
        options = self.app.function.call_args.kwargs
        self.assertIs(options["image"], self.image)
        for name, value in {
            "gpu": "A10", "cpu": 4, "memory": 16384, "timeout": 3600,
            "serialized": True, "include_source": False, "retries": 0,
            "min_containers": 0, "buffer_containers": 0,
        }.items():
            self.assertEqual(options[name], value)
        self.assertEqual(options["volumes"], {"/datasets": volume})

        def func(value):
            return value + 1

        job = runner.submit(func, kwargs={"value": 2})
        runner.submit(func, kwargs={"value": 3})
        self.app.deploy.assert_called_once_with()
        self.function.spawn.assert_any_call(func, {"value": 2})
        self.assertEqual(job.id, "fc-example")
        self.call.get.return_value = {"loss": 0.1}
        self.assertEqual(job.result(timeout=5), {"loss": 0.1})
        self.call.get.assert_called_once_with(timeout=5)
        runner.close()
        self.app.stop.assert_not_called()
        self.call.cancel.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner.submit(func)
        self.assertEqual(job.result(), {"loss": 0.1})

    def test_failed_deployment_can_be_retried(self):
        runner = self.make_runner()
        self.app.deploy.side_effect = [RuntimeError("connection failed"), None]
        with self.assertRaisesRegex(RuntimeError, "connection failed"):
            runner.submit(lambda: 1)
        self.function.spawn.assert_not_called()
        runner.submit(lambda: 2)
        self.assertEqual(self.app.deploy.call_count, 2)

    def test_worker_refreshes_volumes_and_commits_before_return(self):
        volume = Mock(spec=modal.Volume)
        events = []
        volume.reload.side_effect = lambda: events.append("reload")
        volume.commit.side_effect = lambda: events.append("commit")
        self.make_runner(volumes={"/artifacts": volume})

        def train(value):
            events.append("train")
            return value

        self.assertEqual(self.worker(train, {"value": 42}), 42)
        self.assertEqual(events, ["reload", "train", "commit"])
        self.worker(lambda: 1, {})
        self.assertEqual(volume.reload.call_count, 2)

    def test_dispatcher_needs_no_runner_module_remotely(self):
        self.make_runner()
        payload = cloudpickle.dumps(self.worker)
        with patch.dict(sys.modules, {"runner": None}):
            worker = cloudpickle.loads(payload)
            self.assertEqual(worker(lambda: 42, {}), 42)

    def test_worker_and_result_errors_are_not_swallowed(self):
        self.make_runner()

        def fail():
            raise ValueError("bad training data")

        with self.assertRaisesRegex(ValueError, "bad training data"):
            self.worker(fail, {})
        job = self.make_runner().submit(lambda: 1)
        self.call.get.side_effect = [TimeoutError(), ValueError("remote failure"), 42]
        with self.assertRaises(TimeoutError):
            job.result(timeout=0)
        with self.assertRaisesRegex(ValueError, "remote failure"):
            job.result(timeout=1)
        self.assertEqual(job.result(timeout=1), 42)
        self.call.cancel.assert_not_called()

    def test_volume_errors_fail_the_job(self):
        volume = Mock(spec=modal.Volume)
        self.make_runner(volumes={"/artifacts": volume})
        volume.reload.side_effect = RuntimeError("reload failed")
        train = Mock(return_value=42)
        with self.assertRaisesRegex(RuntimeError, "reload failed"):
            self.worker(train, {})
        train.assert_not_called()
        volume.reload.side_effect = None
        volume.commit.side_effect = RuntimeError("commit failed")
        with self.assertRaisesRegex(RuntimeError, "commit failed"):
            self.worker(train, {})

    def test_get_job_does_not_construct_or_redeploy_an_app(self):
        with patch("src.runner.modal.FunctionCall.from_id", return_value=self.call) as lookup:
            job = Runner.get_job("fc-example")
        lookup.assert_called_once_with("fc-example")
        self.assertEqual(job.id, "fc-example")
        self.app.function.assert_not_called()
        self.app.deploy.assert_not_called()

    def test_required_configuration_and_invalid_resources(self):
        for overrides in [
            {"app_name": None}, {"app_name": " "}, {"image": None},
            {"timeout": None}, {"timeout": 0}, {"timeout": 86401},
            {"timeout": True}, {"timeout": 1.5}, {"gpu": ""},
            {"cpu": 0}, {"cpu": -1}, {"cpu": float("nan")},
            {"cpu": float("inf")}, {"cpu": True},
            {"memory_mb": 0}, {"memory_mb": -1}, {"memory_mb": 1.5},
            {"volumes": []}, {"volumes": {"relative": Mock(spec=modal.Volume)}},
            {"volumes": {"/": Mock(spec=modal.Volume)}},
            {"volumes": {"/data": "not-a-volume"}},
        ]:
            with self.subTest(overrides=overrides), self.assertRaises((ValueError, TypeError)):
                self.make_runner(**overrides)
        self.app.deploy.assert_not_called()


class ConfigurationTests(unittest.TestCase):
    def test_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, "Unknown backend"):
            Runner("unknown")

    def test_local_does_not_silently_ignore_remote_options(self):
        for option, value in {
            "app_name": "remote", "image": modal.Image.debian_slim(),
            "gpu": "A10", "cpu": 4, "memory_mb": 1024,
            "timeout": 60, "volumes": {},
        }.items():
            with self.subTest(option=option), self.assertRaises(ValueError):
                Runner("local", **{option: value})

    def test_invalid_job_id(self):
        for job_id in [None, "", 42]:
            with self.subTest(job_id=job_id), self.assertRaises(ValueError):
                Runner.get_job(job_id)


if __name__ == "__main__":
    unittest.main()
