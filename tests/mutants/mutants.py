"""Do the tests notice a mistake? Breaks the code on purpose, one mutant at a time, and expects a test to fail.

  python tests/mutants/mutants.py [text...] [--tests <file or folder>...]

text: only the mutants with one of these texts in the file or in the error; --tests: these tests, instead of the ones of each mutant.
Each mutant ends as: caught (a test failed); ESCAPED (its tests did not see the mistake: write the missing one,
or name the right file if --tests tests/unit catches it); OUTDATED (the code changed: update the mutant); INVALID (the broken code does
not even run, or the tests hung, which proves nothing: fix the mutant).
Exit code: 0 all caught, 1 some was not, 2 nothing was judged (no mutant chosen, or the tests fail without any mutant).

Everything happens in a temporary copy of the files that git knows, never in the code itself. It is a development tool, outside the
package and outside the suite. Standard library and pytest only."""
import argparse, collections, os, re, shutil, subprocess, sys, tempfile, time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
GUARD = 'tests/guards/test_mutants.py'       # it sees that the snippet is gone, whatever the mutant: it would catch them all
TIME_LIMIT_S = 600                           # past it, the broken code hung the tests
NOT_RUN = ('ImportError', 'ModuleNotFoundError', 'NameError')      # any test fails on these: it is not the rule that it checks

# file: what is broken; right: a snippet that appears exactly once in it; broken: what takes its place; error: what would go wrong for
# who uses the library; tests: the ones that must notice it. Tests that are skipped on one system do not serve: choose what runs on both
Mutant = collections.namedtuple('Mutant', 'file right broken error tests')

INVENTORY, UNIT = 'hw_ai_probe/inventory/common.py', 'tests/unit/'
MEASURE_OPENVINO = 'hw_ai_probe/inventory/backends/_measure_openvino.py'
MUTANTS = [
    # the inventory
    Mutant(INVENTORY, "(-dedicated(d), pci_order((d.get('raw') or {}).get('pci_slot')), i)", "(dedicated(d), pci_order((d.get('raw') or {}).get('pci_slot')), i)", 'gpu.0 is the card with the least memory', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "return 0 if d['shared_memory'] else (d['memory_mb'] or 0)", "return d['memory_mb'] or 0",
           'an integrated GPU that uses much RAM becomes gpu.0', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "if d[k] in (None, '') and a.get(k)", "if a.get(k)", 'a runtime overwrites what the system said of a device', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "not certain and _has_twin(cards, at)", "False", 'the index of one of two identical cards is a guess',
           (UNIT + 'test_identical_cards.py',)),
    Mutant(INVENTORY, "not certain and _has_twin(cards, at)", "not certain", 'different cards lose what they had without an address',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/inventory/backends/openvino.py', "INDEXED = True", "INDEXED = False", 'OpenVINO measures a card without knowing which one',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/inventory/backends/vulkan.py', "INDEXED = True", "INDEXED = False", 'Vulkan measures a card without knowing which one',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/inventory/backends/vulkan.py', "d['pci_slot'] = slots[d['backend']['index']]", "pass", 'Vulkan does not use the address of two identical cards',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/inventory/backends/rocm.py', ".lower()                    #", "                    #", 'the address of ROCm never matches the one of the system',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/inventory/backends/_measure_vulkan.py', "if count and len(same) != count: return None", "pass", 'the card left is measured in the place of its twin',
           (UNIT + 'test_measure_vulkan.py',)),
    Mutant(INVENTORY, "if r_user: v = r_user.sub('<user>', v)", "pass", 'the output shows the name of the user', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "if r_host: v = r_host.sub('<host>', v)", "pass", 'the output shows the name of the computer', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "env={**quiet_env(), **os.environ})", "env={**os.environ})", 'the telemetry of the runtimes stays on', (UNIT + 'test_inv_common.py',)),
    Mutant('hw_ai_probe/inventory/backends/directml.py', "QUIET_ENV = {'ORT_DISABLE_TELEMETRY': '1'}", "QUIET_ENV = {}",
           'ONNX Runtime sends usage data when the library probes it', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "with IMPORT_LOCK: return importlib.import_module(name)", "return importlib.import_module(name)",
           'two runtimes load NumPy at the same time and both fail', (UNIT + 'test_inv_common.py',)),
    Mutant('hw_ai_probe/inventory/instructions.py', "with common.IMPORT_LOCK: features =", "features =",
           'the CPU instructions load NumPy while a runtime loads it', (UNIT + 'test_inv_common.py',)),
    Mutant(INVENTORY, "if not paired and a['type'] == 'cpu'", "if False",
           'the only processor is listed twice when a runtime names it with other words', (UNIT + 'test_inv_common.py',)),
    Mutant('hw_ai_probe/inventory/linux.py', "round(float(cpuinfo['bogomips']) / 2) or None", "round(float(cpuinfo['cpu MHz'])) or None",
           'the declared TOPS of the CPU of a virtual machine changes at every reading', (UNIT + 'test_inv_linux.py',)),
    # the measurements: a wrong result never passes as checked
    Mutant('hw_ai_probe/benchmarks.py', "same = hashlib.sha256(destination).digest() == hashlib.sha256(origin).digest()", "same = True",
           'a memory copy that corrupts the data is checked', (UNIT + 'test_benchmarks.py',)),
    Mutant('hw_ai_probe/benchmarks.py', "if free is not None and 2 * int(size_mb) > free * FREE_MEMORY_SHARE:", "if False:",
           'the memory benchmark takes more RAM than is free', (UNIT + 'test_benchmarks.py',)),
    Mutant('hw_ai_probe/ai.py', "ctx, out = ctx or common.Ctx(), []", "out = []",
           'without a context the declared TOPS of a runtime disappear with no error', (UNIT + 'test_ai.py',)),
    Mutant('hw_ai_probe/ai.py', "    ctx = ctx or common.Ctx()\n    lit, t0", "    lit, t0",
           'without a context the AI measurement stops with an error', (UNIT + 'test_ai.py',)),
    Mutant('hw_ai_probe/ai.py', "m.get(k) if ok.get(CHECK_BY_TEST[k]) else None", "m.get(k)", 'TOPS with a wrong answer enter the score', (UNIT + 'test_ai.py',)),
    Mutant('hw_ai_probe/ai.py', "max(by_domain.get(k, 0), x['score'])", "by_domain.get(k, 0) + x['score']",
           'the chips that share the RAM count it several times in the machine score', (UNIT + 'test_ai.py',)),
    Mutant('hw_ai_probe/ai.py', "_weights_gb(billions) * 1024 + MEMORY_HEADROOM_MB <=", "_weights_gb(billions) * 1024 <=",
           'an LLM that leaves no room for its context is said to fit', (UNIT + 'test_ai.py',)),
    Mutant('hw_ai_probe/ai.py', "or t * MEASURE_RAM_PER_MB <= available_mb]", "or t <= available_mb]", 'the AI benchmark takes more RAM than is free', (UNIT + 'test_ai.py',)),
    Mutant(MEASURE_OPENVINO, "if error > TOLERANCE['bandwidth']: notes", "if False: notes",
           'a matrix x vector with a wrong answer counts as memory bandwidth', (UNIT + 'test_measure_openvino.py',)),
    Mutant(MEASURE_OPENVINO, "(2 if test['runs_as'] in ('fp16', 'bf16') else 4)", "2",
           'a bandwidth measured in fp32 is told as half of what it is', (UNIT + 'test_measure_openvino.py',)),
    Mutant('hw_ai_probe/ai.py', "_backends.usable(d, asked=backends)}", "d.get('backends') or []}", 'a card spends minutes on a runtime made for other chips',
           (UNIT + 'test_runtime_vendor.py',)),
    Mutant('hw_ai_probe/inventory/backends/__init__.py', "and (not hasattr(mod, 'can_measure') or mod.can_measure(d))", "",
           'a runtime made for another vendor measures the chip', (UNIT + 'test_runtime_vendor.py',)),
    Mutant('hw_ai_probe/ai.py', "_backends.foreign_hint(d, chosen['backend']) or", "", 'numbers that do not represent the card come without a warning',
           (UNIT + 'test_runtime_vendor.py',)),
    Mutant('hw_ai_probe/inventory/backends/_measure_openvino.py', "ram_after - ram_before > INT4_RAM_FACTOR * mb:", "False:",
           'weights the runtime unpacked count as int4', (UNIT + 'test_measure_openvino.py',)),
    Mutant('hw_ai_probe/inventory/backends/_measure_openvino.py', "    ram_before = _rss_mb()\n    for precision, config in (('fp16', {'INFERENCE_PRECISION_HINT': 'f16'}), ('fp32', F32_OUTPUT)):\n",
           "    for precision, config in (('fp16', {'INFERENCE_PRECISION_HINT': 'f16'}), ('fp32', F32_OUTPUT)):\n        ram_before = _rss_mb()\n",
           'unpacked weights count as int4 when they reuse the RAM of the first try', (UNIT + 'test_measure_openvino.py',)),
    Mutant('hw_ai_probe/chips.py', "bool(measured) and all(r['checked'] for r in measured)", "bool(measured)",
           'a benchmark with a chip that failed is checked', (UNIT + 'test_concurrency.py', UNIT + 'test_vram.py', UNIT + 'test_image.py')),
    Mutant('hw_ai_probe/concurrency.py', "if one and left is not None and n * one + ai.MEMORY_HEADROOM_MB > left:", "if False:",
           'the copies take more RAM than is free', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/concurrency.py', "failed = [a for a in done if not a.get('checked')]", "failed = []",
           'a copy that computes wrong counts as one more job that fits', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/vram.py', "if s['bandwidth_gb_s'] < SPILL_SHARE * best or", "if", 'memory that spilled to the RAM counts as memory of the card', (UNIT + 'test_vram.py',)),
    Mutant('hw_ai_probe/vram.py', "        if not s['checked']: break\n", "", 'a block that came back wrong counts as usable memory', (UNIT + 'test_vram.py',)),
    Mutant('hw_ai_probe/vram.py', "if commit_mb is None or commit_mb >= needed: return None", "return None",
           'filling the card takes the memory the system could still promise to other programs', (UNIT + 'test_vram.py',)),
    Mutant('hw_ai_probe/video.py', "if frames != reference:", "if False:", 'a chip that decodes the wrong picture is checked', (UNIT + 'test_video.py',)),
    Mutant('hw_ai_probe/video.py', "ok = ssim is not None and ssim >= MIN_SSIM_PCT", "ok = ssim is not None", 'an encoder that ruins the picture is checked', (UNIT + 'test_video.py',)),
    Mutant('hw_ai_probe/screen.py', "return before if before == after else CHANGED", "return before", 'a screen that went off during the measure is not told', (UNIT + 'test_screen.py',)),
    Mutant('hw_ai_probe/video.py', "if ok and codec not in self.streams:", "if codec not in self.streams:", 'a ruined clip becomes the one that every chip reads', (UNIT + 'test_video.py',)),
    Mutant('hw_ai_probe/chips.py', "if backends and backend not in backends: continue", "pass", 'a runtime that was not asked for measures the chip', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/chips.py', "self.process.kill(); self.process.wait()", "pass", 'a job that hung stays on the chip during the next measure', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/chips.py', "max(heat) if heat else None", "None", 'the heat of the CPU is never told', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/concurrency.py', "sorted(a['latency_ms'] for a in done)[copies // 2]", "done[0]['latency_ms']",
           'the latency of any copy is told as the one of the middle', (UNIT + 'test_concurrency.py',)),
    Mutant(INVENTORY, "if at: by_slot[n] = at[0]", "pass", 'the index of a runtime goes to the wrong one of two identical cards', (UNIT + 'test_identical_cards.py',)),
    Mutant(INVENTORY, "answer = (free[0], len(fits) == 1)", "answer = (free[0], len(free) == 1)", 'the second of two identical cards gets a guessed index',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/ai.py', "_backends.unplaced(_target(b), plugins.get(b['name'])) or f(", "f(", 'a benchmark measures a card that may be the other one',
           (UNIT + 'test_identical_cards.py',)),
    Mutant('hw_ai_probe/chips.py', "if problem: unplaced = unplaced or problem; continue", "pass", 'a job runs on a card that may be the other one',
           (UNIT + 'test_identical_cards.py',)),
    # the live usage
    Mutant('hw_ai_probe/usage.py', "engines[key] = engines.get(key, 0.0) + v", "engines[key] = v", 'a card shared by two programs shows the usage of one', (UNIT + 'test_usage.py',)),
    Mutant('hw_ai_probe/usage.py', "if len(same_slot) == 1: return same_slot[0]", "pass", 'two identical cards lose their temperature and clock', (UNIT + 'test_usage.py',)),
    Mutant('hw_ai_probe/usage.py', "return named[0] if len(named) == 1 == sum(same(named[0]['name'], r.get('name')) for r in rows) else None", "return named[0]",
           'the reading of one card is shown in its twin', (UNIT + 'test_usage.py',)),
    Mutant('hw_ai_probe/usage.py', "common.pci_order(a.get('pci_slot')), a.get('index', 0)", "a.get('index', 0)", 'gpu.0 of get usage is another card than gpu.0 of get devices',
           (UNIT + 'test_usage.py',)),
    Mutant('hw_ai_probe/gpu_usage.py', "        try: out.extend(mod.device_usage() or [])\n        except Exception: continue",
           "        try: out.extend(mod.device_usage() or [])\n        except ZeroDivisionError: continue", 'one driver that fails takes the reading of every card', (UNIT + 'test_gpu_usage.py',)),
    Mutant('hw_ai_probe/inventory/backends/cuda.py', "'index': index_of.get(c[2])", "'index': 0", 'every process is said to be in the first card',
           (UNIT + 'test_gpu_usage.py',)),
    Mutant('hw_ai_probe/gpu_usage.py', "ids.get((p.get('backend'), p.get('index')))", "f\"gpu.{p.get('index')}\"",
           'the index of the runtime is told as the id of the device, which has another order', (UNIT + 'test_gpu_usage.py',)),
    Mutant('hw_ai_probe/device_processes.py', "if device in unseen: out[-1]['utilization_pct'] = None", "pass",
           'a program that keeps a card busy with CUDA is said to be idle', (UNIT + 'test_device_processes.py',)),
    Mutant('hw_ai_probe/device_processes.py', "{'utilization_pct': None, **dict.fromkeys(MEMORY_FIELDS.values())}", "{'utilization_pct': 0.0, **dict.fromkeys(MEMORY_FIELDS.values(), 0)}",
           'what was not measured is told as zero', (UNIT + 'test_device_processes.py',)),
    Mutant('hw_ai_probe/device_processes.py', "device = ids.get(luid)", "device = ids.get(luid, 'gpu.0')", 'a program in an unknown chip is said to be in the first card',
           (UNIT + 'test_device_processes.py',)),
    Mutant('hw_ai_probe/device_processes.py', "return common.sanitize(sorted(rows, key=_order))", "return sorted(rows, key=_order)", 'the name of a program shows the user',
           (UNIT + 'test_device_processes.py',)),
    Mutant('hw_ai_probe/usage.py', "for v in (memory.get('memory_available_mb'), memory.get('commit_available_mb')) if", "for v in (memory.get('memory_available_mb'),) if",
           'a program is said to fit in the free RAM when the system can no longer promise it', (UNIT + 'test_system_memory.py',)),
    Mutant('hw_ai_probe/usage.py', "if (overcommit or '').strip() == STRICT_OVERCOMMIT and", "if", 'a Linux without a limit of commit is said to be full', (UNIT + 'test_system_memory.py',)),
    Mutant('hw_ai_probe/concurrency.py', "_fall(commit_before, commit_now)", "None", 'the copies take more commit than the system can promise', (UNIT + 'test_concurrency.py',)),
    Mutant('hw_ai_probe/processes.py', "('commit', ctypes.c_size_t), ('peak_commit', ctypes.c_size_t)", "('peak_commit', ctypes.c_size_t), ('commit', ctypes.c_size_t)",
           'the peak of a program is told as what it holds now', (UNIT + 'test_processes.py',)),
    Mutant('hw_ai_probe/processes.py', "key=lambda r: (-(r['commit_used_mb'] or 0), -(r['memory_used_mb'] or 0))", "key=lambda r: -(r['memory_used_mb'] or 0)",
           'the program that holds the memory of the system is far down the list', (UNIT + 'test_processes.py',)),
    Mutant('hw_ai_probe/processes.py', "return sanitize(sorted(", "return (sorted(", 'the name of a program shows the user', (UNIT + 'test_processes.py',)),
    # the program of the caller
    Mutant('hw_ai_probe/run_memory.py', "max(max(now, peak if peak > had else 0) for now, peak in readings)", "max(now for now, peak in readings)", 'a peak of memory between two readings is lost', (UNIT + 'test_custom.py',)),
    Mutant('hw_ai_probe/run_memory.py', "peak if peak > had else 0", "peak", 'a small run shows the memory of an earlier job of the same program', (UNIT + 'test_run_memory.py',)),
    Mutant('hw_ai_probe/run_memory.py', "round(max(during) - before)", "round(max(during))", 'the memory that others already held in the chip counts as of the run', (UNIT + 'test_run_memory.py',)),
    Mutant('hw_ai_probe/run_memory.py', "self._target, self._ram = (pid, since, had), None", "self._target = (pid, since, had)",
           'the memory of who watches counts as of the command', (UNIT + 'test_run_memory.py',)),
    Mutant('hw_ai_probe/sentinel.py', "    finally: ex.stop_memory()", "    finally: pass", 'each run whose output file cannot be opened leaves a reader running for good', (UNIT + 'test_run_memory.py',)),
    Mutant('hw_ai_probe/custom.py', "if end['status'] != 'ok': checked, check = False,", "if False: checked, check = False,", 'a program that failed is checked', (UNIT + 'test_custom.py',)),
    Mutant('hw_ai_probe/custom.py', "elif answer and _signature(answer) in (None, old):", "elif False:", 'the answer of an earlier run is taken for the new one', (UNIT + 'test_custom.py',)),
    Mutant('hw_ai_probe/custom.py', "math.floor(round(similarity * 100, 6)) / 100", "round(similarity, 2)", 'an answer that is almost right is shown as 100%', (UNIT + 'test_custom.py',)),
    Mutant('hw_ai_probe/compare.py', "    if empty: raise Error(", "    if False: raise Error(", 'an empty expected answer approves any program', (UNIT + 'test_compare.py',)),
    # processes and runs
    Mutant('hw_ai_probe/processes.py', "k = ctypes.WinDLL('kernel32')      # its own", "k = ctypes.windll.kernel32      # its own",
           'two readings of the process table at the same time break each other, and a program past its limit goes on', (UNIT + 'test_processes.py',)),
    Mutant('hw_ai_probe/processes.py', "return start is not None and start < since - BIRTH_TOLERANCE_S", "return False",
           'the end of a program reaches the process of someone else, whose dead parent had the same pid', (UNIT + 'test_small_fixes.py',)),
    Mutant('hw_ai_probe/sentinel.py', "if now is not None and abs(now - start) > START_DIFFERENCE_S: return False", "pass",
           'a run that died looks alive because its pid was reused', (UNIT + 'test_regressions_inventory_console.py',)),
    Mutant('hw_ai_probe/sentinel.py', "elapsed > SLOW_FACTOR * start_event['expected_s']", "False", 'a run far beyond its expected time is not stalled', (UNIT + 'test_sentinel.py',)),
    Mutant('hw_ai_probe/sentinel.py', "(p.poll() is None or reader.is_alive())", "p.poll() is None", 'a child of a command that ended holds the watcher past the limit',
           (UNIT + 'test_sentinel.py',)),
    Mutant('hw_ai_probe/sentinel.py', "        end(); ex.error(f'{type(e).__name__}: {e}'); raise", "        ex.error(f'{type(e).__name__}: {e}'); raise",
           'Ctrl+C leaves the command running with no one watching it', (UNIT + 'test_sentinel.py',)),
    Mutant('hw_ai_probe/sentinel.py', "if None in (born, now) or abs(now - born) <= START_DIFFERENCE_S: end_tree(p.pid, since)", "end_tree(p.pid, since)",
           'a program of someone else is ended because it got the pid of a command that had ended', (UNIT + 'test_sentinel.py',)),
    Mutant('hw_ai_probe/temporary.py', " and not sentinel.process_alive(int(ours[1]))", "", 'the folder of a benchmark that is running is removed',
           (UNIT + 'test_temporary.py',)),
    Mutant('hw_ai_probe/temporary.py', " and time.time() - os.lstat(path).st_mtime > STALE_S", "", 'a folder in which a child still works is removed',
           (UNIT + 'test_temporary.py',)),
    Mutant('hw_ai_probe/benchmarks.py', "if n.startswith(scratch_prefix(pid))]", "if n.startswith('hw-ai-probe-')]",
           'the files of another benchmark in the same folder are removed', (UNIT + 'test_benchmark_process.py',)),
    Mutant('hw_ai_probe/processes.py', "sentinel.process_alive(p, start): sentinel._end_tree(p)", "False: pass",
           'the program of the caller goes on using the chip past the limit', (UNIT + 'test_benchmark_process.py',)),
    Mutant('hw_ai_probe/benchmark_process.py', "sentinel.process_alive(p, start) and not processes.is_zombie(p)", "False",
           'a process that could not be ended is said to be stopped', (UNIT + 'test_benchmark_process.py',)),
    Mutant('hw_ai_probe/benchmark_process.py', "if code == 0 and answer is not None: return answer", "if answer is not None: return answer",
           'an error of the benchmark comes back as its result', (UNIT + 'test_benchmark_process.py',)),
    Mutant('hw_ai_probe/benchmark_process.py', "if warning: (warn or commands._warn)(warning)", "pass", 'a measure made on battery comes back with no warning',
           (UNIT + 'test_benchmark_process.py',)),
    # the console, the contract and the files
    Mutant('hw_ai_probe/console.py', "outside = [o for o in op if o not in c['options'] and o not in GLOBAL_OPTIONS]", "outside = []",
           'an option with a typing mistake is ignored in silence', (UNIT + 'test_console.py',)),
    Mutant('hw_ai_probe/console.py', "e.message, e.hint = sanitize(e.message), sanitize(e.hint)", "pass", 'an error message shows the folder of the user', (UNIT + 'test_regressions_inventory_console.py',)),
    Mutant('hw_ai_probe/contract.py', "for k in value if k not in spec]", "for k in ()]", 'a field outside the contract goes unnoticed', (UNIT + 'test_contract_validator.py',)),
    Mutant('hw_ai_probe/measurements.py', "    os.replace(tmp, path)\n", "", 'the measurements are never written to their file', (UNIT + 'test_measurements.py',)),
    # the smoke test: a version that broke a chip is not approved
    Mutant('hw_ai_probe/smoke.py', "expect(not failed, 'chips that gave no result', *failed)", "expect(len(failed) < len(rows), 'chips that gave no result', *failed)",
           'one chip that works approves a version that broke another', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/smoke.py', "if unsupported: raise Skip(", "if len(unsupported) == len(rows): raise Skip(",
           'a chip that nothing measured passes in silence', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/smoke.py', "if unseen or any(seen): continue", "if unseen or seen: continue",
           'a program at 0% in every reading passes for the one that keeps the chip busy', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/smoke.py', "self.env.update(dict.fromkeys(('TMPDIR', 'TEMP', 'TMP'), str(temp)))", "pass",
           'the programs of the smoke test leave files behind', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/smoke.py', " and screen_is_off(lib): dark", ": dark",
           'a library that no longer sees who uses an integrated GPU is approved', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/smoke.py', "for pid in descendants(process.pid):", "for pid in ():",
           'the smoke test leaves a job on the chip when it is ended', (UNIT + 'test_smoke_script.py',)),
    Mutant('hw_ai_probe/commands.py', "failed=lambda r: r['failed_count'] > 0", "failed=None",
           'a broken installation ends with exit code 0', (UNIT + 'test_console_smoke.py',)),
]


def _path(root, rel): return os.path.join(root, *rel.split('/'))


def _read(path):
    with open(path, encoding='utf-8') as f: return f.read()


def _write(path, text):
    with open(path, 'w', encoding='utf-8', newline='\n') as f: f.write(text)


def outdated(mutant, root):
    """why the mutant no longer matches the code in root, or None"""
    if not os.path.isfile(_path(root, mutant.file)): return f'{mutant.file} does not exist'
    count = _read(_path(root, mutant.file)).count(mutant.right)
    if count != 1: return f'the right snippet appears {count} times in {mutant.file}, not once'
    if mutant.right == mutant.broken: return 'the broken snippet is the right one'
    missing = [t for t in mutant.tests if not os.path.exists(_path(root, t))]
    if missing or not mutant.tests: return f'tests that do not exist: {", ".join(missing) or "none given"}'
    return None


def _copy(root, folder):
    """copies the project to folder: the files that git knows and the new ones that it does not ignore"""
    sys.path.insert(0, _path(ROOT, 'tests/guards'))
    try: from repo_files import repo_files
    finally: sys.path.pop(0)
    for rel in repo_files(root):
        target = _path(folder, rel); os.makedirs(os.path.dirname(target), exist_ok=True); shutil.copyfile(_path(root, rel), target)


def _run(folder, tests):
    """(did they pass, the first failed test as (name, reason) or None, the end of the output) of these tests in folder"""
    env = {k: v for k, v in os.environ.items() if k not in ('PYTEST_ADDOPTS', 'PYTHONPATH', 'PYTHONSAFEPATH')}     # the code of the copy, not an installed one
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', COLUMNS='500')      # no bytecode: a mutant of the same size and second would run the one before
    cmd = [sys.executable, '-m', 'pytest', *tests, '-q', '-x', '-rf', '--tb=no', '-p', 'no:cacheprovider', f'--ignore={GUARD}']
    try: r = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=TIME_LIMIT_S)
    except subprocess.TimeoutExpired: return False, None, f'the tests took more than {TIME_LIMIT_S} s'
    failed = re.search(r'^FAILED \S*?::(.+?)(?: - (.*))?$', r.stdout, re.M)
    return r.returncode == 0, failed and (failed.group(1), failed.group(2) or ''), '\n'.join((r.stdout + r.stderr).strip().splitlines()[-5:])


def _judge(mutant, folder, tests):
    """(the verdict, what explains it) of one mutant; the copy in folder ends as it was"""
    why = outdated(mutant, folder)
    if why: return 'OUTDATED', why
    path = _path(folder, mutant.file); right = _read(path); broken = right.replace(mutant.right, mutant.broken)
    if path.endswith('.py'):
        try: compile(broken, mutant.file, 'exec')
        except SyntaxError as e: return 'INVALID', f'the broken code is not Python: {e}'
    _write(path, broken)
    try: passed, failed, end = _run(folder, tests)
    finally: _write(path, right)
    if passed: return 'ESCAPED', f'no test noticed it: {", ".join(tests)}'
    if not failed: return 'INVALID', f'no test failed, the run did: {end}'                 # a module that does not import is an error, not a failure
    name, reason = failed
    return ('INVALID', f'the broken code does not run: {reason}') if reason.startswith(NOT_RUN) else ('caught', f'by {name}')


def main(argv=None, mutants=None, root=ROOT):
    parser = argparse.ArgumentParser(description='Breaks the code on purpose, in a copy, and expects a test to fail.')
    parser.add_argument('text', nargs='*', help='only the mutants with one of these texts in the file or in the error')
    parser.add_argument('--tests', nargs='+', help='run these tests instead of the ones of each mutant')
    args = parser.parse_args(argv); t0 = time.time()
    chosen = [m for m in (MUTANTS if mutants is None else mutants) if not args.text or any(t.lower() in f'{m.file} {m.error}'.lower() for t in args.text)]
    if not chosen: print(f'no mutant has this text: {" ".join(args.text)}'); return 2
    caught = 0
    with tempfile.TemporaryDirectory(prefix='hw-ai-probe-mutants-', ignore_cleanup_errors=True) as folder:
        _copy(root, folder)
        tests = args.tests or [t for t in dict.fromkeys(t for m in chosen for t in m.tests) if os.path.exists(_path(folder, t))]
        passed, failed, end = _run(folder, tests)
        if not passed: print(f'the tests fail without any mutant: fix them first, or every mutant would look noticed\n{end}'); return 2
        for m in chosen:
            verdict, why = _judge(m, folder, args.tests or m.tests); caught += verdict == 'caught'
            print(f'{verdict:<9} {m.error}  ({m.file}; {why})', flush=True)
    print(f'\n{caught}/{len(chosen)} mutants caught in {time.time() - t0:.0f} s')
    return 0 if caught == len(chosen) else 1


if __name__ == '__main__': sys.exit(main())
