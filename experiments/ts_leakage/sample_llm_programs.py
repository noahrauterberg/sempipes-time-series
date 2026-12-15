"""Sample N programs per prompt / input view from the unchanged SemPipes operator, cache in llm_programs.json.

Run from this folder: python sample_llm_programs.py [N]. Needs ACADEMIC_CLOUD_API_KEY (.env in repo root).
Same data and frames as ts_leakage.ipynb (data code duplicated in ts_leakage_data.py).
"""

import json
import sys
from pathlib import Path

import sempipes
from sempipes import academiccloud_llm
from sempipes.operators.sem_gen_features_caafe import LLMFeatureGenerator
from ts_leakage_data import EMPTY, PROMPTS, frames

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODEL, TEMPERATURE = "qwen3-coder-next", 0.7
CACHE = Path(__file__).parent / "llm_programs.json"

sempipes.update_config(llm_for_code_generation=academiccloud_llm(MODEL, temperature=TEMPERATURE, num_retries=3))
llm = json.loads(CACHE.read_text())
llm.setdefault("prompts", {}).update(PROMPTS)
samples = llm.setdefault("samples", {"model": MODEL, "temperature": TEMPERATURE, "code": {}})
for key, frame in frames().items():
    done = samples["code"].setdefault(key, [])
    while len(done) < N:
        generator = LLMFeatureGenerator(PROMPTS[key], 6, _memory=[], _inspirations=[])
        generator.fit(frame)
        done.append(generator.generated_code_)
        print(f"{key}: {len(done)}/{N}{'  (fallback: no features)' if generator.generated_code_.strip() == EMPTY.strip() else ''}", flush=True)
        CACHE.write_text(json.dumps(llm, indent=1))
