import asyncio
import json
import math
import re
import uuid
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict
import multiprocessing
import queue

import subprocess
import tempfile
import os
import base64


def clean_memory():
    """Check memory usage in Docker containers and kill processes consuming more than 5% memory."""
    containers = ["eda_env", "iverilog", "verilog-eval"]
    
    for container in containers:
        try:
            
            # Get memory usage statistics using ps command
            ps_process = subprocess.run(
                ["docker", "exec", container, "bash", "-c", 
                 "ps aux --sort=-%mem | awk 'NR>1 {if($4>=0.3) print $2, $4, $11}'"],
                capture_output=True,
                text=True,
                timeout=15
            )
            
            if ps_process.returncode == 0 and ps_process.stdout.strip():
                lines = ps_process.stdout.strip().split('\n')
                for line in lines:
                    if line.strip():
                        parts = line.split()
                        if len(parts) >= 3:
                            pid = parts[0]
                            mem_percent = parts[1]
                            process_name = ' '.join(parts[2:])
                            
                            print(f"Container {container}: Process {process_name} (PID: {pid}) using {mem_percent}% memory")
                            
                            # Kill the process
                            kill_process = subprocess.run(
                                ["docker", "exec", container, "bash", "-c", f"kill -9 {pid}"],
                                capture_output=True,
                                text=True,
                                timeout=10
                            )
                            
                            if kill_process.returncode == 0:
                                print(f"Successfully killed process {pid} in container {container}")
                            else:
                                print(f"Failed to kill process {pid} in container {container}: {kill_process.stderr}")
            else:
                print(f"No high memory usage processes found in container {container}")
                
        except subprocess.TimeoutExpired:
            print(f"Timeout when checking container {container}")
        except Exception as e:
            print(f"Error checking memory usage in container {container}: {e}")


def extract_verilog(completion: str) -> str:
    pattern = re.compile(r"```verilog\n(.*?)```", re.DOTALL)
    matches = pattern.findall(completion)
    extracted_answer = matches[-1] if len(matches) >= 1 else ""
    return extracted_answer


def resp_format_reward(completions):
    """Reward function that checks if the reasoning process is enclosed within <think> and </think> tags, while the final answer is enclosed within <answer> and </answer> tags."""
    pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
    completion_contents = [completion for completion in completions]
    matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]



def run_iverilog(name, code, testbench):
    unique_id = uuid.uuid4().hex
    encoded_code = base64.b64encode(code.encode()).decode()
    testbench_b64 = base64.b64encode(testbench.encode()).decode()
    ret_val = 0.0
    compile_reward = 0.0
    try: 
        folder_path = f"/code_test/{name}_{unique_id}"
        subprocess.run(
            ["docker", "exec", "verilog-eval", "bash", "-c", f'mkdir {folder_path}'],
            capture_output=True,
            text=True,
            timeout=5
        )

        subprocess.run(
            ["docker", "exec", "verilog-eval", "bash", "-c", f'echo "{encoded_code}" | base64 -d > {folder_path}/design.v'],
            capture_output=True,
            text=True,
            timeout=2
        )
        subprocess.run(
            ["docker", "exec", "verilog-eval", "bash", "-c", f"echo '{testbench_b64}' | base64 -d > {folder_path}/testbench.v"],
            capture_output=True,
            text=True,
            timeout=1
        )
        compile_process = subprocess.run(
            ["docker", "exec", "verilog-eval", "bash", "-c", 
                f'iverilog -Wall -Winfloop -Wno-timescale -g2012 -o {folder_path}/a.out {folder_path}/design.v {folder_path}/testbench.v'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if compile_process.returncode == 0:   
            compile_reward = 1.0
            sim_process = subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", f'vvp {folder_path}/a.out'],
                capture_output=True,
                text=True,
                timeout=5
            )

            if sim_process.returncode == 0:
                if "pass" in sim_process.stdout.lower():
                    ret_val = 1.0
                else:
                    match = re.search(r'Mismatches: ([0-9]*) in ([0-9]*) samples', sim_process.stdout)
                    if match:
                        cor, tot = [int(i) for i in match.groups()]
                        if cor == 0:
                            ret_val = 1.0
        if ret_val == 0.0:
            subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f'mkdir {folder_path}'],
                capture_output=True,
                text=True,
                timeout=5
            )

            subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f'echo "{encoded_code}" | base64 -d > {folder_path}/design.v'],
                capture_output=True,
                text=True,
                timeout=5
            )
            subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f"echo '{testbench_b64}' | base64 -d > {folder_path}/testbench.v"],
                capture_output=True,
                text=True,
                timeout=5
            )
            compile_process_1 = subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", 
                    f'iverilog -o {folder_path}/a.out {folder_path}/design.v {folder_path}/testbench.v'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if compile_process_1.returncode == 0:   
                compile_reward = 1.0
                sim_process = subprocess.run(
                    ["docker", "exec", "iverilog", "bash", "-c", f'vvp {folder_path}/a.out'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )

                if sim_process.returncode == 0:
                    if "pass" in sim_process.stdout.lower():
                        ret_val = 1.0
                    else:
                        match = re.search(r'Mismatches: ([0-9]*) in ([0-9]*) samples', sim_process.stdout)
                        if match:
                            cor, tot = [int(i) for i in match.groups()]
                            if cor == 0:
                                ret_val = 1.0 
        return ret_val, compile_reward
    except Exception as e:
        print(f"Error from run_iverilog for completion {name}: {e}")
        return 0.0, 0.0
    finally:
        try:
            subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", f'rm -rf {folder_path}'],
                capture_output=True,
                text=True,
                timeout=1
            )
            subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f'rm -rf {folder_path}'],
                capture_output=True,
                text=True,
                timeout=1
            )
        except:
            pass

def run_synthesis_ppa_vector(name, code, top_module, gold_ppa_metrics, prefer_vector):

    try:        
        # Create a folder with the name
        folder_path = f"/root/{name}"
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'mkdir -p {folder_path}'],
            capture_output=True,
            text=True,
            timeout=1
        )
        encoded_code = base64.b64encode(code.encode()).decode()
        # Copy the design code to the folder
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'echo "{encoded_code}" | base64 -d > {folder_path}/design.v'],
            capture_output=True,
            text=True,
            timeout=1
        )
        
        # Copy the run_synthesis_ppa.sh script to the folder
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'cp /root/ppa_scripts/run_synthesis_ppa.sh {folder_path}/'],
            capture_output=True,
            text=True,
            timeout=3
        )
        
        # Run the synthesis and PPA analysis script inside the Docker container in the new folder
        process = subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", 
                f'cd {folder_path} && export PATH="/root/oss-cad-suite/bin:$PATH" && TOP_MODULE={top_module} INPUT_VERILOG={folder_path}/design.v {folder_path}/run_synthesis_ppa.sh'],
            capture_output=True,
            text=True,
            timeout=10
        )
        
        if process.returncode != 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0  # Error in execution

        # Get the content from the PPA metrics JSON file
        ppa_metrics_process = subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'cat {folder_path}/ppa_metrics.json'],
            capture_output=True,
            text=True,
            timeout=2
        )
        

        
        if ppa_metrics_process.returncode != 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0  # Error in execution

        # Parse the PPA JSON output
        ppa_metrics = json.loads(ppa_metrics_process.stdout)
        # Example: Use total power as a reward metric
        total_power = ppa_metrics.get("power", {}).get("total_power_W", 0.0)
        total_area = ppa_metrics.get("area", {}).get("design_area_um2", 0.0)
        total_delay = ppa_metrics.get("performance", {}).get("max_path_delay_ns", 0.0)

        if gold_ppa_metrics == None:
            if total_power > 0 and total_area > 0 and total_delay >= 0:
                return 0.1, 0.0, 0.0, 0.0, 1.0
            else:
                return 0.0, 0.0, 0.0, 0.0, 0.0
        else:
            gold_power = gold_ppa_metrics.get("power", {}).get("total_power_W", 0.0)
            gold_area = gold_ppa_metrics.get("area", {}).get("design_area_um2", 0.0)
            gold_delay = gold_ppa_metrics.get("performance", {}).get("max_path_delay_ns", 0.0)

            if gold_power > 0 and gold_area > 0 and gold_delay >= 0:
                if total_power > 0 and total_area > 0 and total_delay >= 0:
                    if gold_power * gold_area * gold_delay == 0 or total_power * total_area * total_delay == 0:
                        return 0.1, 0.0, 0.0, 0.0, 1.0
                    else:
                        ratio = (gold_power/total_power) * prefer_vector["power"] + (gold_area/total_area) * prefer_vector["area"] + (gold_delay/total_delay) * prefer_vector["delay"]
                        # Clamp the ratio between 0.5 and 3.0
                        ratio = max(0.1, min(ratio,3))
                        power_ratio = min(3.0, gold_power/total_power)
                        delay_ratio = min(3.0, gold_delay/total_delay)
                        area_ratio = min(3.0, gold_area/total_area)
                        return ratio, power_ratio, area_ratio, delay_ratio, 1.0
                else:
                    return 0.0, 0.0, 0.0, 0.0, 0.0
            else:
                if total_power > 0 and total_area > 0 and total_delay >= 0:
                    return 0.1, 0.0, 0.0, 0.0, 1.0
                else:
                    return 0.0, 0.0, 0.0, 0.0, 0.0

    except Exception as e:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    finally:
        # Clean up temporary files
        try:
            subprocess.run(
                ["docker", "exec", "eda_env", "bash", "-c", f'rm -rf {folder_path}'],
                timeout=10,
                capture_output=True
            )
        except:
            pass


def verilog_code_reward_prefer(completions, verification_infos, names, gold_ppa_metrics, prefer_vectors) -> list[float]:
    """Reward function that evaluates Verilog code snippets using the E2B code interpreter.

    Assumes the dataset contains a `verification_info` column with testbenches.
    """

    code_snippets = [extract_verilog(completion) for completion in completions]
    rewards = [0.0] * len(completions)  # Initialize rewards with 0.0
    function_rewards = [0.0] * len(completions)
    syntax_rewards = [0.0] * len(completions)
    synth_rewards = [0.0] * len(completions)    
    ppa_rewards = [0.0] * len(completions)
    power_rewards = [0.0] * len(completions)
    area_rewards = [0.0] * len(completions)
    delay_rewards = [0.0] * len(completions)
    # First phase: Function correctness evaluation
    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (code, info, name) in enumerate(zip(code_snippets, verification_infos, names)):
            testbench = info["testbench"]
            future = executor.submit(run_iverilog, name, code, testbench)
            futures.append((i, future))

        for i, future in futures:
            try:
                reward, syntax_reward = future.result()
                if isinstance(reward, float):
                    rewards[i] = reward
                    function_rewards[i] = reward
                if isinstance(syntax_reward, float):
                    syntax_rewards[i] = syntax_reward
            except Exception as e:
                print(f"Error from verilog-eval for completion {i}: {e}")

    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (reward, code, info, name, gold_ppa_metric, prefer_vector) in enumerate(zip(rewards, code_snippets, verification_infos, names, gold_ppa_metrics, prefer_vectors)):
            if reward > 0 and info["top_module"]:
                future = executor.submit(
                    run_synthesis_ppa_vector,
                    f"{name}_{uuid.uuid4().hex}",  # Unique folder name
                    code,
                    info["top_module"],
                    gold_ppa_metric, 
                    prefer_vector
                )
                futures.append((i, future))
            else:
                futures.append((i, None))
        for idx, future in futures:
            if future is None:
                continue
            try:
                reward, power_reward, area_reward, delay_reward, synth_reward = future.result()
                if isinstance(reward, float):
                    ppa_rewards[idx] = reward
                if isinstance(synth_reward, float): 
                    synth_rewards[idx] = synth_reward
                if isinstance(power_reward, float):
                    power_rewards[idx] = power_reward
                if isinstance(area_reward, float):
                    area_rewards[idx] = area_reward
                if isinstance(delay_reward, float):
                    delay_rewards[idx] = delay_reward
            except Exception as e:
                print(f"Error from synthesis-ppa-vector for completion {idx}: {e}")
        

    reward_dict_list = []
    # Combine function and PPA rewards
    for i in range(len(rewards)):
        reward_dict = {}
        rewards[i] = rewards[i] + ppa_rewards[i]
        reward_dict["function_reward"] = function_rewards[i]
        reward_dict["syntax_reward"] = syntax_rewards[i]
        reward_dict["synth_reward"] = synth_rewards[i]
        reward_dict["ppa_reward"] = ppa_rewards[i]
        reward_dict["power_reward"] = power_rewards[i]
        reward_dict["area_reward"] = area_rewards[i]
        reward_dict["delay_reward"] = delay_rewards[i]
        reward_dict["score"] = rewards[i]
        reward_dict_list.append(reward_dict)
    

    return reward_dict_list



def verilog_code_reward_prefer_nofilter(completions, verification_infos, names, gold_ppa_metrics, prefer_vectors) -> list[float]:
    """Reward function that evaluates Verilog code snippets using the E2B code interpreter.

    Assumes the dataset contains a `verification_info` column with testbenches.
    """

    code_snippets = [extract_verilog(completion) for completion in completions]
    rewards = [0.0] * len(completions)  # Initialize rewards with 0.0
    function_rewards = [0.0] * len(completions)
    syntax_rewards = [0.0] * len(completions)
    synth_rewards = [0.0] * len(completions)    
    ppa_rewards = [0.0] * len(completions)
    power_rewards = [0.0] * len(completions)
    area_rewards = [0.0] * len(completions)
    delay_rewards = [0.0] * len(completions)
    # First phase: Function correctness evaluation
    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (code, info, name) in enumerate(zip(code_snippets, verification_infos, names)):
            testbench = info["testbench"]
            future = executor.submit(run_iverilog, name, code, testbench)
            futures.append((i, future))

        for i, future in futures:
            try:
                reward, syntax_reward = future.result()
                if isinstance(reward, float):
                    rewards[i] = reward
                    function_rewards[i] = reward
                if isinstance(syntax_reward, float):
                    syntax_rewards[i] = syntax_reward
            except Exception as e:
                print(f"Error from verilog-eval for completion {i}: {e}")

    with ThreadPoolExecutor() as executor:
        futures = []
        for i, (reward, code, info, name, gold_ppa_metric, prefer_vector) in enumerate(zip(rewards, code_snippets, verification_infos, names, gold_ppa_metrics, prefer_vectors)):
            if info["top_module"]:
                future = executor.submit(
                    run_synthesis_ppa_vector,
                    f"{name}_{uuid.uuid4().hex}",  # Unique folder name
                    code,
                    info["top_module"],
                    gold_ppa_metric, 
                    prefer_vector
                )
                futures.append((i, future))
            else:
                futures.append((i, None))
        for idx, future in futures:
            if future is None:
                continue
            try:
                reward, power_reward, area_reward, delay_reward, synth_reward = future.result()
                if isinstance(reward, float):
                    ppa_rewards[idx] = reward
                if isinstance(synth_reward, float): 
                    synth_rewards[idx] = synth_reward
                if isinstance(power_reward, float):
                    power_rewards[idx] = power_reward
                if isinstance(area_reward, float):
                    area_rewards[idx] = area_reward
                if isinstance(delay_reward, float):
                    delay_rewards[idx] = delay_reward
                if function_rewards[idx] == 0:
                    ppa_rewards[idx] = 0.0
                    synth_rewards[idx] = 0.0
                    power_rewards[idx] = 0.0
                    area_rewards[idx] = 0.0
                    delay_rewards[idx] = 0.0
            except Exception as e:
                print(f"Error from synthesis-ppa-vector for completion {idx}: {e}")
        

    reward_dict_list = []
    # Combine function and PPA rewards
    for i in range(len(rewards)):
        reward_dict = {}
        rewards[i] = rewards[i] + ppa_rewards[i]
        reward_dict["function_reward"] = function_rewards[i]
        reward_dict["syntax_reward"] = syntax_rewards[i]
        reward_dict["synth_reward"] = synth_rewards[i]
        reward_dict["ppa_reward"] = ppa_rewards[i]
        reward_dict["power_reward"] = power_rewards[i]
        reward_dict["area_reward"] = area_rewards[i]
        reward_dict["delay_reward"] = delay_rewards[i]
        reward_dict["score"] = rewards[i]
        reward_dict_list.append(reward_dict)
    

    return reward_dict_list


def verilog_code_reward_prefer_naive(completions, verification_infos, names, gold_ppa_metrics, prefer_vectors) -> list[float]:
    """Serial version of reward function that evaluates Verilog code snippets one by one without ThreadPoolExecutor.

    Assumes the dataset contains a `verification_info` column with testbenches.
    """

    code_snippets = [extract_verilog(completion) for completion in completions]
    rewards = [0.0] * len(completions)  # Initialize rewards with 0.0
    function_rewards = [0.0] * len(completions)
    syntax_rewards = [0.0] * len(completions)
    synth_rewards = [0.0] * len(completions)    
    ppa_rewards = [0.0] * len(completions)
    power_rewards = [0.0] * len(completions)
    area_rewards = [0.0] * len(completions)
    delay_rewards = [0.0] * len(completions)
    
    # First phase: Function correctness evaluation (serial)
    for i, (code, info, name) in enumerate(zip(code_snippets, verification_infos, names)):
        try:
            testbench = info["testbench"]
            reward, syntax_reward = run_iverilog(name, code, testbench)
            if isinstance(reward, float):
                rewards[i] = reward
                function_rewards[i] = reward
            if isinstance(syntax_reward, float):
                syntax_rewards[i] = syntax_reward
        except Exception as e:
            print(f"Error from verilog-eval for completion {i}: {e}")

    # Second phase: PPA evaluation (serial) - evaluate all samples
    for i, (code, info, name, gold_ppa_metric, prefer_vector) in enumerate(zip(code_snippets, verification_infos, names, gold_ppa_metrics, prefer_vectors)):
        if info["top_module"]:
            try:
                ppa_reward, power_reward, area_reward, delay_reward, synth_reward = run_synthesis_ppa_vector(
                    f"{name}_{uuid.uuid4().hex}",  # Unique folder name
                    code,
                    info["top_module"],
                    gold_ppa_metric, 
                    prefer_vector
                )
                if isinstance(ppa_reward, float):
                    ppa_rewards[i] = ppa_reward
                if isinstance(synth_reward, float): 
                    synth_rewards[i] = synth_reward
                if isinstance(power_reward, float):
                    power_rewards[i] = power_reward
                if isinstance(area_reward, float):
                    area_rewards[i] = area_reward
                if isinstance(delay_reward, float):
                    delay_rewards[i] = delay_reward
            except Exception as e:
                print(f"Error from synthesis-ppa-vector for completion {i}: {e}")

    reward_dict_list = []
    # Combine function and PPA rewards, but zero out PPA rewards if function reward is 0
    for i in range(len(rewards)):
        reward_dict = {}
        # If function reward is 0, set PPA and synthesis rewards to 0
        if function_rewards[i] == 0:
            ppa_rewards[i] = 0.0
            synth_rewards[i] = 0.0
            power_rewards[i] = 0.0
            area_rewards[i] = 0.0
            delay_rewards[i] = 0.0
        
        rewards[i] = rewards[i] + ppa_rewards[i]
        reward_dict["function_reward"] = function_rewards[i]
        reward_dict["syntax_reward"] = syntax_rewards[i]
        reward_dict["synth_reward"] = synth_rewards[i]
        reward_dict["ppa_reward"] = ppa_rewards[i]
        reward_dict["power_reward"] = power_rewards[i]
        reward_dict["area_reward"] = area_rewards[i]
        reward_dict["delay_reward"] = delay_rewards[i]
        reward_dict["score"] = rewards[i]
        reward_dict_list.append(reward_dict)

    return reward_dict_list


def verilog_code_reward_noparallel(completions, verification_infos, names, gold_ppa_metrics, prefer_vectors) -> list[float]:
    """Serial version of reward function that evaluates Verilog code snippets one by one without ThreadPoolExecutor.

    Assumes the dataset contains a `verification_info` column with testbenches.
    """

    code_snippets = [extract_verilog(completion) for completion in completions]
    rewards = [0.0] * len(completions)  # Initialize rewards with 0.0
    function_rewards = [0.0] * len(completions)
    syntax_rewards = [0.0] * len(completions)
    synth_rewards = [0.0] * len(completions)    
    ppa_rewards = [0.0] * len(completions)
    power_rewards = [0.0] * len(completions)
    area_rewards = [0.0] * len(completions)
    delay_rewards = [0.0] * len(completions)
    
    # First phase: Function correctness evaluation (serial)
    for i, (code, info, name) in enumerate(zip(code_snippets, verification_infos, names)):
        try:
            testbench = info["testbench"]
            reward, syntax_reward = run_iverilog(name, code, testbench)
            if isinstance(reward, float):
                rewards[i] = reward
                function_rewards[i] = reward
            if isinstance(syntax_reward, float):
                syntax_rewards[i] = syntax_reward
        except Exception as e:
            print(f"Error from verilog-eval for completion {i}: {e}")

    # Second phase: PPA evaluation (serial) - evaluate all samples
    for i, (code, info, name, gold_ppa_metric, prefer_vector) in enumerate(zip(code_snippets, verification_infos, names, gold_ppa_metrics, prefer_vectors)):
        if rewards[i] > 0.2 and info["top_module"]:
            try:
                ppa_reward, power_reward, area_reward, delay_reward, synth_reward = run_synthesis_ppa_vector(
                    f"{name}_{uuid.uuid4().hex}",  # Unique folder name
                    code,
                    info["top_module"],
                    gold_ppa_metric, 
                    prefer_vector
                )
                if isinstance(ppa_reward, float):
                    ppa_rewards[i] = ppa_reward
                if isinstance(synth_reward, float): 
                    synth_rewards[i] = synth_reward
                if isinstance(power_reward, float):
                    power_rewards[i] = power_reward
                if isinstance(area_reward, float):
                    area_rewards[i] = area_reward
                if isinstance(delay_reward, float):
                    delay_rewards[i] = delay_reward
            except Exception as e:
                print(f"Error from synthesis-ppa-vector for completion {i}: {e}")

    reward_dict_list = []
    # Combine function and PPA rewards, but zero out PPA rewards if function reward is 0
    for i in range(len(rewards)):
        reward_dict = {}
        
        rewards[i] = rewards[i] + ppa_rewards[i]
        reward_dict["function_reward"] = function_rewards[i]
        reward_dict["syntax_reward"] = syntax_rewards[i]
        reward_dict["synth_reward"] = synth_rewards[i]
        reward_dict["ppa_reward"] = ppa_rewards[i]
        reward_dict["power_reward"] = power_rewards[i]
        reward_dict["area_reward"] = area_rewards[i]
        reward_dict["delay_reward"] = delay_rewards[i]
        reward_dict["score"] = rewards[i]
        reward_dict_list.append(reward_dict)

    return reward_dict_list