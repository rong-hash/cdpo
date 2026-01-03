import argparse
import json
import os
import re
import uuid
import base64
import subprocess
import statistics
import math
from tqdm import tqdm

def calculate_pass_at_k(n, c, k):
    """
    Calculate pass@k for a single problem.
    n: total number of samples
    c: number of correct samples
    k: number of attempts (1, 5, or 10)
    """
    if n < k or n - c < k:
        return 1.0
    
    # Calculate 1 - C(n-c, k) / C(n, k)
    numerator = math.comb(n - c, k)
    denominator = math.comb(n, k)
    
    if denominator == 0:
        return 0.0
    
    return 1.0 - (numerator / denominator)

def calculate_model_pass_at_k(problem_results, k_values=[1, 5, 10]):
    """
    Calculate pass@k metrics for a model across all problems.
    problem_results: dict of problem_id -> result info
    k_values: list of k values to calculate (default: [1, 5, 10])
    """
    pass_at_k_results = {}
    
    for k in k_values:
        pass_at_k_scores = []
        valid_problems = 0
        
        for problem_id, result in problem_results.items():
            individual_results = result.get('individual_results', [])
            if not individual_results:
                continue
                
            n = len(individual_results)
            c = sum(1 for r in individual_results if r == 1.0)  # Count perfect scores
            
            if n >= k:  # Only consider problems with enough samples
                pass_at_k_score = calculate_pass_at_k(n, c, k)
                pass_at_k_scores.append(pass_at_k_score)
                valid_problems += 1
        
        # Calculate average pass@k across all valid problems
        if pass_at_k_scores:
            pass_at_k_results[f'pass@{k}'] = {
                'score': statistics.mean(pass_at_k_scores),
                'valid_problems': valid_problems,
                'total_problems': len(problem_results)
            }
        else:
            pass_at_k_results[f'pass@{k}'] = {
                'score': 0.0,
                'valid_problems': 0,
                'total_problems': len(problem_results)
            }
    
    return pass_at_k_results

def load_json(filename):
    if filename.endswith('.jsonl'):
        data = []
        with open(filename, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        return data
    else:
        with open(filename, 'r') as f:
            return json.load(f)

def run_synthesis_ppa(name, code, top_module, gold_ppa_metrics):
    try:        
        # Create a folder with the name
        folder_path = f"/root/{name}"
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'mkdir -p {folder_path}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        encoded_code = base64.b64encode(code.encode()).decode()
        # Copy the design code to the folder
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'echo "{encoded_code}" | base64 -d > {folder_path}/design.v'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        # Copy the run_synthesis_ppa.sh script to the folder
        subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'cp /root/ppa_scripts/run_synthesis_ppa.sh {folder_path}/'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        # Run the synthesis and PPA analysis script inside the Docker container in the new folder
        process = subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", 
                f'cd {folder_path} && export PATH="/root/oss-cad-suite/bin:$PATH" && TOP_MODULE={top_module} INPUT_VERILOG={folder_path}/design.v {folder_path}/run_synthesis_ppa.sh'],
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if process.returncode != 0:
            return None, None  # Error in execution

        # Get the content from the PPA metrics JSON file
        ppa_metrics_process = subprocess.run(
            ["docker", "exec", "eda_env", "bash", "-c", f'cat {folder_path}/ppa_metrics.json'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if ppa_metrics_process.returncode != 0:
            return None, None  # Error in execution

        # Parse the PPA JSON output
        ppa_metrics = json.loads(ppa_metrics_process.stdout)
        total_power = ppa_metrics.get("power", {}).get("total_power_W", 0.0)
        total_area = ppa_metrics.get("area", {}).get("design_area_um2", 0.0)
        total_delay = ppa_metrics.get("performance", {}).get("max_path_delay_ns", 0.0)

        if gold_ppa_metrics is None:
            if total_power > 0 and total_area > 0 and total_delay >= 0:
                # Return default ratios of 1.0 when no gold reference exists
                ppa_ratios = {
                    'power_ratio': 1.0,
                    'area_ratio': 1.0,
                    'delay_ratio': 1.0,
                    'adp_ratio': 1.0,  # Area × Delay Product
                    'edp_ratio': 1.0,  # Energy × Delay Product (Power × Delay)
                    'edap_ratio': 1.0  # Energy × Delay × Area Product
                }
                return 0.1, ppa_ratios
            else:
                return None, None
        else:
            gold_power = gold_ppa_metrics.get("power", {}).get("total_power_W", 0.0)
            gold_area = gold_ppa_metrics.get("area", {}).get("design_area_um2", 0.0)
            gold_delay = gold_ppa_metrics.get("performance", {}).get("max_path_delay_ns", 0.0)

            if gold_power > 0 and gold_area > 0 and gold_delay >= 0:
                if total_power > 0 and total_area > 0 and total_delay >= 0:
                    # Calculate individual ratios (current/gold - smaller is better)
                    power_ratio = total_power / gold_power
                    area_ratio = total_area / gold_area
                    delay_ratio = total_delay / gold_delay
                    
                    # Calculate composite metrics
                    adp_ratio = area_ratio * delay_ratio  # Area × Delay Product
                    edp_ratio = power_ratio * delay_ratio  # Energy × Delay Product
                    edap_ratio = power_ratio * delay_ratio * area_ratio  # Energy × Delay × Area Product
                    
                    ppa_ratios = {
                        'power_ratio': power_ratio,
                        'area_ratio': area_ratio,
                        'delay_ratio': delay_ratio,
                        'adp_ratio': adp_ratio,
                        'edp_ratio': edp_ratio,
                        'edap_ratio': edap_ratio
                    }
                    
                    # Use inverse of EDAP as the overall score (smaller is better)
                    overall_score = 1.0 / max(0.1, edap_ratio)
                    return overall_score, ppa_ratios
                else:
                    return None, None
            else:
                if total_power > 0 and total_area > 0 and total_delay >= 0:
                    # Return default ratios when gold metrics are invalid
                    ppa_ratios = {
                        'power_ratio': 1.0,
                        'area_ratio': 1.0,
                        'delay_ratio': 1.0,
                        'adp_ratio': 1.0,
                        'edp_ratio': 1.0,
                        'edap_ratio': 1.0
                    }
                    return 0.1, ppa_ratios
                else:
                    return None, None

    except Exception as e:
        return None, None
    finally:
        # Clean up temporary files
        try:
            subprocess.run(
                ["docker", "exec", "eda_env", "bash", "-c", f'rm -rf {folder_path}'],
                timeout=5,
                capture_output=True
            )
        except:
            pass

def run_iverilog(name, code, testbench):
    unique_id = uuid.uuid4().hex
    encoded_code = base64.b64encode(code.encode()).decode()
    testbench_b64 = base64.b64encode(testbench.encode()).decode()
    ret_val = 0.0
    try: 
        folder_path = f"/code_test/{name}_{unique_id}"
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
        compile_process = subprocess.run(
            ["docker", "exec", "iverilog", "bash", "-c", 
                f'iverilog -o {folder_path}/a.out {folder_path}/design.v {folder_path}/testbench.v'],
            capture_output=True,
            text=True,
            timeout=5
        )
        if compile_process.returncode == 0:   
            sim_process = subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f'vvp {folder_path}/a.out'],
                capture_output=True,
                text=True,
                timeout=30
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
                ["docker", "exec", "verilog-eval", "bash", "-c", f'mkdir {folder_path}'],
                capture_output=True,
                text=True,
                timeout=5
            )

            subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", f'echo "{encoded_code}" | base64 -d > {folder_path}/design.v'],
                capture_output=True,
                text=True,
                timeout=5
            )
            subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", f"echo '{testbench_b64}' | base64 -d > {folder_path}/testbench.v"],
                capture_output=True,
                text=True,
                timeout=5
            )
            compile_process_1 = subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", 
                    f'iverilog -Wall -Winfloop -Wno-timescale -g2012 -o {folder_path}/a.out {folder_path}/design.v {folder_path}/testbench.v'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if compile_process_1.returncode == 0:   
                sim_process = subprocess.run(
                    ["docker", "exec", "verilog-eval", "bash", "-c", f'vvp {folder_path}/a.out'],
                    capture_output=True,
                    text=True,
                    timeout=30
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
        if ret_val == 0.0 and (compile_process.returncode == 0 or compile_process_1.returncode == 0):
            ret_val = 0.2
        return ret_val
    except Exception as e:
        print(f"Error running iverilog for {name}: {str(e)}")
        return 0.0
    finally:
        try:
            subprocess.run(
                ["docker", "exec", "verilog-eval", "bash", "-c", f'rm -rf {folder_path}'],
                capture_output=True,
                text=True,
                timeout=5
            )
            subprocess.run(
                ["docker", "exec", "iverilog", "bash", "-c", f'rm -rf {folder_path}'],
                capture_output=True,
                text=True,
                timeout=5
            )
        except:
            pass

def calculate_ppa_statistics(ppa_ratios_list):
    """Calculate max, avg, min statistics for PPA metrics within a single problem"""
    if not ppa_ratios_list:
        return None
    
    metrics = ['power_ratio', 'area_ratio', 'delay_ratio', 'adp_ratio', 'edp_ratio', 'edap_ratio']
    stats = {}
    
    for metric in metrics:
        values = [ppa[metric] for ppa in ppa_ratios_list if ppa and metric in ppa]
        if values:
            stats[metric] = {
                'max': max(values),
                'avg': statistics.mean(values),
                'min': min(values)
            }
        else:
            stats[metric] = {'max': 0.0, 'avg': 0.0, 'min': 0.0}
    
    return stats

def calculate_model_ppa_statistics(problem_results):
    """Calculate mean of max, mean of avg, mean of min across all problems for a model"""
    metrics = ['power_ratio', 'area_ratio', 'delay_ratio', 'adp_ratio', 'edp_ratio', 'edap_ratio']
    model_stats = {}
    
    # Collect problem-level statistics for each metric
    for metric in metrics:
        max_values = []
        avg_values = []
        min_values = []
        
        for problem_id, result in problem_results.items():
            if result.get('ppa_statistics') and metric in result['ppa_statistics']:
                problem_stats = result['ppa_statistics'][metric]
                if problem_stats['max'] > 0:  # Only include valid problems
                    max_values.append(problem_stats['max'])
                    avg_values.append(problem_stats['avg'])
                    min_values.append(problem_stats['min'])
        
        # Calculate mean of max, mean of avg, mean of min across problems
        if max_values:
            model_stats[metric] = {
                'mean_of_max': statistics.mean(max_values),
                'mean_of_avg': statistics.mean(avg_values),
                'mean_of_min': statistics.mean(min_values),
                'problems_with_data': len(max_values)
            }
        else:
            model_stats[metric] = {
                'mean_of_max': 0.0,
                'mean_of_avg': 0.0,
                'mean_of_min': 0.0,
                'problems_with_data': 0
            }
    
    return model_stats

def benchmark_model(model_config, testbench_data, benchmark_type):
    """Benchmark a single model configuration"""
    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_config['name']} on {benchmark_type} benchmark")
    print(f"{'='*60}")
    
    # Load generated code for this model with benchmark type
    generated_code_path = f"generated_code/rtllm_{model_config['name']}_{benchmark_type}.jsonl"
    
    if not os.path.exists(generated_code_path):
        print(f"Warning: Generated code file not found: {generated_code_path}")
        return None
    
    print(f"Loading generated code from {generated_code_path}")
    generated_code = load_json(generated_code_path)
    
    # Create dictionaries for quick lookup
    testbenches = {}
    top_modules = {}
    ppa_metrics = {}
    for item in testbench_data:
        if "problem_id" in item and "verification_info" in item and "testbench" in item["verification_info"]:
            testbenches[item["problem_id"]] = item["verification_info"]["testbench"]
            if "top_module" in item["verification_info"]:
                top_modules[item["problem_id"]] = item["verification_info"]["top_module"]
            if "ppa_metrics" in item:
                ppa_metrics[item["problem_id"]] = item["ppa_metrics"]
    
    # Group generated code by problem_id
    problem_codes = {}
    for entry in generated_code:
        problem_id = entry.get("problem_id")
        if problem_id not in problem_codes:
            problem_codes[problem_id] = []
        problem_codes[problem_id].append(entry.get("completion", ""))
    
    print(f"Found {len(problem_codes)} unique problems with generated code")
    
    # Track results
    results = {}
    problems_solved = 0
    problems_with_ppa_data = 0
    
    # Track compilation, functional correctness, and synthesis statistics across all samples
    total_samples = 0
    compiled_samples = 0
    functional_samples = 0
    synthesized_samples = 0
    
    for problem_id, codes in tqdm(problem_codes.items(), desc=f"Verifying {model_config['name']}"):
        if problem_id not in testbenches:
            continue
            
        testbench = testbenches[problem_id]
        top_module = top_modules.get(problem_id, None)
        gold_ppa_metric = ppa_metrics.get(problem_id, None)
        
        problem_results = []
        problem_ppa_ratios = []
        any_passed = False
        
        problem_compiled_count = 0
        problem_functional_count = 0
        problem_synthesized_count = 0
        
        for i, code in enumerate(codes):
            if not code.strip():
                continue
                
            total_samples += 1
            
            # Test functional correctness (includes compilation check)
            result = run_iverilog(f"{problem_id}_{i}", code, testbench)
            problem_results.append(result)
            
            # Check if sample compiled (result >= 0.2 means it compiled but may not pass tests)
            if result >= 0.2:
                compiled_samples += 1
                problem_compiled_count += 1
            
            # Check if sample is functionally correct (result == 1.0 means it passes all tests)
            if result == 1.0:
                functional_samples += 1
                problem_functional_count += 1
            
            # If passes functionally and has top_module, run PPA analysis
            if result == 1.0 and top_module:
                ppa_score, ppa_ratios = run_synthesis_ppa(f"{problem_id}_{i}", code, top_module, gold_ppa_metric)
                if ppa_ratios:
                    synthesized_samples += 1
                    problem_synthesized_count += 1
                    problem_ppa_ratios.append(ppa_ratios)
            
            if result == 1.0:
                any_passed = True
        
        if any_passed:
            problems_solved += 1
            
        if problem_ppa_ratios:
            problems_with_ppa_data += 1
        
        results[problem_id] = {
            "individual_results": problem_results,
            "any_passed": any_passed,
            "pass_rate": sum(1 for r in problem_results if r == 1.0) / len(problem_results) if problem_results else 0,
            "ppa_ratios": problem_ppa_ratios,
            "ppa_statistics": calculate_ppa_statistics(problem_ppa_ratios),
            "compiled_samples": problem_compiled_count,
            "functional_samples": problem_functional_count,
            "synthesized_samples": problem_synthesized_count,
            "total_samples": len(codes)
        }
    
    # Calculate overall statistics
    total_problems = len(results)
    success_rate = problems_solved / total_problems if total_problems > 0 else 0
    compile_rate = compiled_samples / total_samples if total_samples > 0 else 0
    functional_rate = functional_samples / total_samples if total_samples > 0 else 0
    synthesis_rate = synthesized_samples / total_samples if total_samples > 0 else 0
    model_ppa_stats = calculate_model_ppa_statistics(results)
    
    # Calculate pass@k metrics
    pass_at_k_stats = calculate_model_pass_at_k(results)
    
    model_summary = {
        "model_name": model_config['name'],
        "total_problems": total_problems,
        "problems_solved": problems_solved,
        "success_rate": success_rate,
        "problems_with_ppa_data": problems_with_ppa_data,
        "total_samples": total_samples,
        "compiled_samples": compiled_samples,
        "functional_samples": functional_samples,
        "synthesized_samples": synthesized_samples,
        "compile_rate": compile_rate,
        "functional_rate": functional_rate,
        "synthesis_rate": synthesis_rate,
        "model_ppa_statistics": model_ppa_stats,
        "pass_at_k_statistics": pass_at_k_stats,
        "detailed_results": results
    }
    
    # Print summary
    print(f"\nResults for {model_config['name']}:")
    print(f"  Problems solved: {problems_solved}/{total_problems} ({success_rate:.2%})")
    print(f"  Problems with PPA data: {problems_with_ppa_data}")
    print(f"  Total generated samples: {total_samples}")
    print(f"  Successfully compiled samples: {compiled_samples}/{total_samples} ({compile_rate:.2%})")
    print(f"  Functionally correct samples: {functional_samples}/{total_samples} ({functional_rate:.2%})")
    print(f"  Successfully synthesized samples: {synthesized_samples}/{total_samples} ({synthesis_rate:.2%})")
    
    # Print pass@k metrics
    if pass_at_k_stats:
        print(f"  Pass@k metrics:")
        for k in [1, 5, 10]:
            if f'pass@{k}' in pass_at_k_stats:
                stats = pass_at_k_stats[f'pass@{k}']
                print(f"    pass@{k}: {stats['score']:.3f} ({stats['valid_problems']}/{stats['total_problems']} problems)")
    
    if model_ppa_stats:
        print(f"  PPA Statistics (Mean of Max/Mean of Avg/Mean of Min across problems):")
        for metric in ['power_ratio', 'area_ratio', 'delay_ratio', 'adp_ratio', 'edp_ratio', 'edap_ratio']:
            stats = model_ppa_stats[metric]
            print(f"    {metric}: {stats['mean_of_max']:.3f}/{stats['mean_of_avg']:.3f}/{stats['mean_of_min']:.3f} ({stats['problems_with_data']} problems)")
    
    return model_summary

def main():
    parser = argparse.ArgumentParser(description='Benchmark multiple models on RTLLM with PPA analysis.')
    parser.add_argument('--testbench_path', type=str, default="benchmark/rtllm_bencmark_ppa.json",
                        help='Path to the testbench json file')
    parser.add_argument('--output_path', type=str, default="multi_model_benchmark_results.json",
                        help='Path to save verification results')
    parser.add_argument('--benchmark_type', type=str, default="ppa", 
                        choices=['ppa', 'area', 'power', 'delay', 'area_delay', 'power_delay'],
                        help='Type of benchmark to run (ppa, area, power, delay, area_delay, power_delay)')
    args = parser.parse_args()

    # Define all models from benchmark_ppa.sh
    models = [
        {"name": "CodeQwen1.5-7B-Verilog-DAPO-ppa-prefer-hf", "path": "/public/public_extends/CodeQwen1.5-7B-Verilog-DAPO-ppa-prefer-hf"},
        {"name": "deepseek-coder-7b-instruct-v1.5-dapo-ppa-prefer-hf", "path": "/public/public_extends/deepseek-coder-7b-instruct-v1.5-dapo-ppa-prefer-hf"},
        {"name": "Qwen2.5-7B-Verilog-DAPO-ppa-prefer-hf", "path": "/public/public_extends/Qwen2.5-7B-Verilog-DAPO-ppa-prefer-hf"},
        {"name": "CodeLlama-7b-Instruct-Verilog-DAPO-ppa-prefer-hf", "path": "/public/public_extends/CodeLlama-7b-Instruct-Verilog-DAPO-ppa-prefer-hf"},
        {"name": "CodeLlama-7b-Instruct-hf", "path": "/public/public_extends/CodeLlama-7b-Instruct-hf"},
        {"name": "CodeQwen1.5-7B", "path": "/public/public_extends/CodeQwen1.5-7B"},
        {"name": "deepseek-coder-7b-instruct-v1.5", "path": "/public/public_extends/deepseek-coder-7b-instruct-v1.5"},
        {"name": "Qwen2.5-Coder-7B-Instruct", "path": "/public/Qwen2.5-Coder-7B-Instruct"},
        {"name": "RTLCoder-Mistral", "path": "/public/public_extends/RTLCoder-Mistral"},
        {"name": "RTLCoder-Deepseek-v1.1", "path": "/public/public_extends/RTLCoder-Deepseek-v1.1"},
        {"name": "CodeV-CL-7B", "path": "/public/public_extends/CodeV-CL-7B"},
        {"name": "CodeV-DS-6.7B", "path": "/public/public_extends/CodeV-DS-6.7B"},
        {"name": "CodeV-QW-7B", "path": "/public/public_extends/CodeV-QW-7B"},
        {"name": "deepseek-coder-7b-instruct-v1.5-origen", "path": "/public/public_extends/deepseek-coder-7b-instruct-v1.5"},  # LoRA variant
        {"name": "gpt-4o", "path": None},
        {"name": "o1", "path": None},
    ]

    # Update testbench path based on benchmark type
    if args.benchmark_type != "ppa":
        # Use benchmark-specific dataset if available
        benchmark_testbench_path = f"benchmark/rtllm_bencmark_{args.benchmark_type}.json"
        if os.path.exists(benchmark_testbench_path):
            testbench_path = benchmark_testbench_path
        else:
            testbench_path = args.testbench_path
    else:
        testbench_path = args.testbench_path
    
    # Load testbenches
    print(f"Loading testbenches from {testbench_path}")
    testbench_data = load_json(testbench_path)
    print(f"Found {len(testbench_data)} testbench entries")
    
    # Benchmark each model
    all_results = []
    
    for model_config in models:
        try:
            result = benchmark_model(model_config, testbench_data, args.benchmark_type)
            if result:
                all_results.append(result)
        except Exception as e:
            print(f"Error benchmarking {model_config['name']}: {str(e)}")
            continue
    
    # Update output path to include benchmark type
    if args.benchmark_type != "ppa":
        output_path = f"multi_model_benchmark_results_{args.benchmark_type}.json"
    else:
        output_path = args.output_path
    
    # Calculate aggregate compilation, functional, and synthesis statistics
    total_all_samples = sum(r['total_samples'] for r in all_results)
    total_all_compiled = sum(r['compiled_samples'] for r in all_results)
    total_all_functional = sum(r['functional_samples'] for r in all_results)
    total_all_synthesized = sum(r['synthesized_samples'] for r in all_results)
    overall_compile_rate = total_all_compiled / total_all_samples if total_all_samples > 0 else 0
    overall_functional_rate = total_all_functional / total_all_samples if total_all_samples > 0 else 0
    overall_synthesis_rate = total_all_synthesized / total_all_samples if total_all_samples > 0 else 0

    # Create comprehensive summary
    comprehensive_summary = {
        "benchmark_summary": {
            "benchmark_type": args.benchmark_type,
            "total_models_tested": len(all_results),
            "testbench_dataset": testbench_path,
            "aggregate_statistics": {
                "total_samples_all_models": total_all_samples,
                "total_compiled_all_models": total_all_compiled,
                "total_functional_all_models": total_all_functional,
                "total_synthesized_all_models": total_all_synthesized,
                "overall_compile_rate": overall_compile_rate,
                "overall_functional_rate": overall_functional_rate,
                "overall_synthesis_rate": overall_synthesis_rate
            },
            "metrics_explanation": {
                "compile_rate": "Percentage of generated samples that compile successfully (syntactic correctness)",
                "functional_rate": "Percentage of generated samples that pass all functional tests (functional correctness)",
                "synthesis_rate": "Percentage of generated samples that pass functional tests and can be synthesized",
                "pass_at_k": "Probability that at least one of k attempts succeeds, calculated using: 1 - C(n-c,k)/C(n,k) where n=total samples, c=correct samples",
                "power_ratio": "Current power / Gold power (smaller is better)",
                "area_ratio": "Current area / Gold area (smaller is better)", 
                "delay_ratio": "Current delay / Gold delay (smaller is better)",
                "adp_ratio": "Area-Delay Product ratio (area_ratio × delay_ratio)",
                "edp_ratio": "Energy-Delay Product ratio (power_ratio × delay_ratio)",
                "edap_ratio": "Energy-Delay-Area Product ratio (power_ratio × delay_ratio × area_ratio)",
                "statistics_explanation": {
                    "mean_of_max": "Mean of the maximum PPA ratios across all problems",
                    "mean_of_avg": "Mean of the average PPA ratios across all problems", 
                    "mean_of_min": "Mean of the minimum PPA ratios across all problems"
                }
            }
        },
        "model_results": all_results
    }
    
    # Save comprehensive results
    with open(output_path, 'w') as f:
        json.dump(comprehensive_summary, f, indent=2)
    
    # Print final summary
    print(f"\n{'='*80}")
    print(f"FINAL BENCHMARK SUMMARY - {args.benchmark_type.upper()}")
    print(f"{'='*80}")
    print(f"Benchmark type: {args.benchmark_type}")
    print(f"Models tested: {len(all_results)}")
    print(f"Results saved to: {output_path}")
    
    # Sort models by success rate
    all_results.sort(key=lambda x: x['success_rate'], reverse=True)
    
    print(f"\nModel Rankings by Success Rate:")
    print(f"{'Rank':<4} {'Model':<50} {'Solved':<12} {'Rate':<8} {'pass@1':<8} {'pass@5':<8} {'pass@10':<9} {'PPA Prob':<9} {'Comp Rate':<10} {'Func Rate':<10} {'Synth Rate':<11}")
    print("-" * 180)
    
    for i, result in enumerate(all_results, 1):
        pass_at_k = result.get('pass_at_k_statistics', {})
        pass1 = pass_at_k.get('pass@1', {}).get('score', 0.0)
        pass5 = pass_at_k.get('pass@5', {}).get('score', 0.0)
        pass10 = pass_at_k.get('pass@10', {}).get('score', 0.0)
        
        print(f"{i:<4} {result['model_name']:<50} {result['problems_solved']}/{result['total_problems']:<6} "
              f"{result['success_rate']:<8.2%} {pass1:<8.3f} {pass5:<8.3f} {pass10:<9.3f} {result['problems_with_ppa_data']:<9} "
              f"{result['compile_rate']:<10.2%} {result['functional_rate']:<10.2%} {result['synthesis_rate']:<11.2%}")
    
    # PPA comparison for models with valid samples
    models_with_ppa = [r for r in all_results if r['problems_with_ppa_data'] > 0]
    if models_with_ppa:
        print(f"\nPPA Metrics Comparison (Mean of Average across problems - smaller is better):")
        print(f"{'Model':<50} {'Power':<8} {'Area':<8} {'Delay':<8} {'ADP':<8} {'EDP':<8} {'EDAP':<8}")
        print("-" * 110)
        
        for result in models_with_ppa:
            if result['model_ppa_statistics']:
                stats = result['model_ppa_statistics']
                print(f"{result['model_name']:<50} "
                      f"{stats['power_ratio']['mean_of_avg']:<8.3f} "
                      f"{stats['area_ratio']['mean_of_avg']:<8.3f} "
                      f"{stats['delay_ratio']['mean_of_avg']:<8.3f} "
                      f"{stats['adp_ratio']['mean_of_avg']:<8.3f} "
                      f"{stats['edp_ratio']['mean_of_avg']:<8.3f} "
                      f"{stats['edap_ratio']['mean_of_avg']:<8.3f}")
        
        print(f"\nDetailed PPA Statistics (Mean of Max/Mean of Avg/Mean of Min):")
        for result in models_with_ppa:
            if result['model_ppa_statistics']:
                print(f"\n{result['model_name']}:")
                stats = result['model_ppa_statistics']
                for metric in ['power_ratio', 'area_ratio', 'delay_ratio', 'adp_ratio', 'edp_ratio', 'edap_ratio']:
                    metric_stats = stats[metric]
                    print(f"  {metric}: {metric_stats['mean_of_max']:.3f}/{metric_stats['mean_of_avg']:.3f}/{metric_stats['mean_of_min']:.3f} ({metric_stats['problems_with_data']} problems)")

    # Pass@k Comparison
    print(f"\n{'='*80}")
    print(f"PASS@K METRICS COMPARISON")
    print(f"{'='*80}")
    print(f"{'Model':<50} {'pass@1':<10} {'pass@5':<10} {'pass@10':<10} {'Valid Probs':<12}")
    print("-" * 110)
    
    for result in all_results:
        pass_at_k = result.get('pass_at_k_statistics', {})
        pass1 = pass_at_k.get('pass@1', {}).get('score', 0.0)
        pass5 = pass_at_k.get('pass@5', {}).get('score', 0.0)
        pass10 = pass_at_k.get('pass@10', {}).get('score', 0.0)
        valid_probs = pass_at_k.get('pass@1', {}).get('valid_problems', 0)
        total_probs = pass_at_k.get('pass@1', {}).get('total_problems', 0)
        
        print(f"{result['model_name']:<50} "
              f"{pass1:<10.3f} {pass5:<10.3f} {pass10:<10.3f} {valid_probs}/{total_probs:<9}")

    # Compilation, Functional Correctness, and Synthesis Success Rates Summary
    print(f"\n{'='*90}")
    print(f"COMPILATION, FUNCTIONAL CORRECTNESS, AND SYNTHESIS SUCCESS RATES")
    print(f"{'='*90}")
    print(f"{'Model':<50} {'Total':<7} {'Compiled':<9} {'Comp%':<7} {'Functional':<11} {'Func%':<7} {'Synthesized':<11} {'Synth%':<8}")
    print("-" * 130)
    
    for result in all_results:
        print(f"{result['model_name']:<50} "
              f"{result['total_samples']:<7} "
              f"{result['compiled_samples']:<9} "
              f"{result['compile_rate']:<7.1%} "
              f"{result['functional_samples']:<11} "
              f"{result['functional_rate']:<7.1%} "
              f"{result['synthesized_samples']:<11} "
              f"{result['synthesis_rate']:<8.1%}")
    
    # Calculate aggregate statistics
    total_all_samples = sum(r['total_samples'] for r in all_results)
    total_all_compiled = sum(r['compiled_samples'] for r in all_results)
    total_all_functional = sum(r['functional_samples'] for r in all_results)
    total_all_synthesized = sum(r['synthesized_samples'] for r in all_results)
    
    if total_all_samples > 0:
        overall_compile_rate = total_all_compiled / total_all_samples
        overall_functional_rate = total_all_functional / total_all_samples
        overall_synthesis_rate = total_all_synthesized / total_all_samples
        
        print("-" * 130)
        print(f"{'OVERALL AGGREGATE':<50} "
              f"{total_all_samples:<7} "
              f"{total_all_compiled:<9} "
              f"{overall_compile_rate:<7.1%} "
              f"{total_all_functional:<11} "
              f"{overall_functional_rate:<7.1%} "
              f"{total_all_synthesized:<11} "
              f"{overall_synthesis_rate:<8.1%}")
        
        print(f"\nKey Insights:")
        print(f"  • Total samples across all models: {total_all_samples:,}")
        print(f"  • Overall compilation success rate: {overall_compile_rate:.2%}")
        print(f"  • Overall functional correctness rate: {overall_functional_rate:.2%}")
        print(f"  • Overall synthesis success rate: {overall_synthesis_rate:.2%}")
        print(f"  • Compilation indicates syntactic correctness")
        print(f"  • Functional correctness indicates passing all test cases")
        print(f"  • Synthesis indicates functional correctness + successful PPA analysis")

if __name__ == "__main__":
    main()
