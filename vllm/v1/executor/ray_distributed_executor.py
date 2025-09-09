# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future
from typing import Union

from vllm.executor.ray_distributed_executor import (  # noqa
    RayDistributedExecutor as RayDistributedExecutorV0)
from vllm.v1.executor.abstract import Executor
from vllm.v1.outputs import ModelRunnerOutput


class FutureWrapper(Future):
    """A wrapper around a Ray output reference to meet the interface
    of .execute_model().
    """

    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def result(self, timeout=None):
        if timeout is not None:
            raise NotImplementedError("timeout is not supported")
        return self.ref.get()


class RayDistributedExecutor(RayDistributedExecutorV0, Executor):
    """Ray distributed executor using Ray Compiled Graphs."""

    @property
    def max_concurrent_batches(self) -> int:
        """Ray distributed executor supports pipeline parallelism,
        meaning that it allows PP size batches to be executed concurrently.
        """
        return self.parallel_config.pipeline_parallel_size

    def execute_model(
        self,
        scheduler_output,
    ) -> Union[ModelRunnerOutput, Future[ModelRunnerOutput]]:
        #返回值可以是Future 或者ModelRunnerOutput
        #如果是Future 说明是异步的，需要等待结果
        #如果是ModelRunnerOutput 说明是同步的，直接返回结果
        """Execute the model on the Ray workers.

        Args:
            scheduler_output: The scheduler output to execute.

        Returns:
            The model runner output.
        """
        #1. 构建DAG self._compiled_ray_dag
        #2. 执行DAG self.forward_dag.execute(scheduler_output) 返回tp=4 last_pp_rank的结果 
        #   是一个有4个元素的list
        #3. 返回结果 使用了tp，4个tp结果相同，只返回第一个给executor即可

        #pp中间结果的传输可以选择使用nccl/auto

        # Build the compiled DAG for the first time.
        if self.forward_dag is None:  # type: ignore
            self.forward_dag = self._compiled_ray_dag(enable_asyncio=False)

        refs = self.forward_dag.execute(scheduler_output)  # type: ignore

        # When PP is not used, we block here until the result is available.
        #同步返回答案 即pp_size=1 在这里阻塞一直到结果返回
        if self.max_concurrent_batches == 1:
            return refs[0].get()

        # When PP is used, we return a FutureWrapper immediately so that
        # the scheduler can yield to the next batch.
        #pp_size>1 异步返回答案 即直接在这里返回 等到后面真的要使用结果的时候才会阻塞
        return FutureWrapper(refs[0])
