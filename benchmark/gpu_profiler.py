import threading
import time
from pynvml import (
    nvmlInit,
    nvmlShutdown,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetUtilizationRates,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetTemperature,
    nvmlDeviceGetClockInfo,
    NVMLError,
    NVML_TEMPERATURE_GPU,
    NVML_CLOCK_GRAPHICS
) 

class GPUProfiler:
    # Class-level variables to safely track global NVML state across threads
    _instance_count = 0
    _init_lock = threading.Lock()

    def __init__(self, gpu_id=0, interval=0.05):
        """
        interval:
            sampling interval in seconds
        """
        # Safely initialize NVML only once globally
        with GPUProfiler._init_lock:
            if GPUProfiler._instance_count == 0:
                nvmlInit()
            GPUProfiler._instance_count += 1

        self.handle = nvmlDeviceGetHandleByIndex(gpu_id)
        self.interval = interval
        self.running = False
        self.samples = []
        self.thread = None

    ###################################################

    def _profile(self):

        while self.running:
            try:
                util = nvmlDeviceGetUtilizationRates(self.handle)

                mem = nvmlDeviceGetMemoryInfo(self.handle)

                power = nvmlDeviceGetPowerUsage(self.handle) / 1000

                temp = nvmlDeviceGetTemperature(
                    self.handle,
                    NVML_TEMPERATURE_GPU
                )

                clock = nvmlDeviceGetClockInfo(
                    self.handle,
                    NVML_CLOCK_GRAPHICS
                )

                self.samples.append({
                    "time": time.perf_counter(),
                    "gpu_util": util.gpu,
                    "mem_util": util.memory,
                    "memory_used_mb": int(mem.used) / (1024**2),
                    "memory_total_mb": int(mem.total) / (1024**2),
                    "power_watts": power,
                    "temperature": temp,
                    "clock_mhz": clock
                })
                
            except NVMLError as e:
                # Catch the uninitialized status string dynamically
                if "Uninitialized" in str(e):
                    break # Safely stop loop if another thread shut down NVML
                pass      # Ignore occasional telemetry read hiccups

            time.sleep(self.interval)

    ###################################################

    def start(self):
        self.samples = []
        self.running = True
        self.thread = threading.Thread(target=self._profile)
        self.thread.start()

    ###################################################

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()

    ###################################################

    def get_samples(self):
        return self.samples
    
    ###################################################

    def summary(self):
        if len(self.samples) == 0:
            return {}

        gpu_utils = [s["gpu_util"] for s in self.samples]
        mem_utils = [s["mem_util"] for s in self.samples]
        power = [s["power_watts"] for s in self.samples]
        temp = [s["temperature"] for s in self.samples]
        clocks = [s["clock_mhz"] for s in self.samples]
        mem_used = [s["memory_used_mb"] for s in self.samples]

        return {
            "avg_gpu_util": sum(gpu_utils)/len(gpu_utils),
            "peak_gpu_util": max(gpu_utils),
            "avg_mem_util": sum(mem_utils)/len(mem_utils),
            "peak_mem_used_mb": max(mem_used),
            "avg_power": sum(power)/len(power),
            "peak_power": max(power),
            "avg_temperature": sum(temp)/len(temp),
            "peak_temperature": max(temp),
            "avg_clock": sum(clocks)/len(clocks),
            "peak_clock": max(clocks)
        }

    ###################################################

    def shutdown(self):
        """
        Safely decrements instance count and shuts down NVML 
        only when all profilers are done.
        """
        with GPUProfiler._init_lock:
            if GPUProfiler._instance_count > 0:
                GPUProfiler._instance_count -= 1
                if GPUProfiler._instance_count == 0:
                    try:
                        nvmlShutdown()
                    except NVMLError:
                        pass

        # numl
        # simulate on cpu cxl  
        # llm compass - simulator kinda stuff 
        # cxl.cache, cxl.io, cxl.mem ;;;
        # latency check between 
        # 
        #
        #
        #
