"""Greedy generation loops on the ONNX files inference4j runs, the same steps as inference4j's GenerationEngine.

Encoder-decoder (Marian, Flan-T5; EncoderDecoderSession): the prompt's tokens plus EOS go through the encoder once;
the first decoder step (decoder_model.onnx) starts from decoder_start_token_id and returns the cross-attention cache,
which stays fixed, and the first self-attention cache; every further token runs decoder_with_past_model.onnx with
both caches. Decoder-only (GPT-2; OnnxGenerativeSession): the prompt minus its last token fills the KV cache, then
each token (starting with the prompt's last) runs the same graph with the cache, attention mask and position id.
Both: argmax of the last logits, stop at EOS or after max_new_tokens; the last token is not fed back.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from harness import inference4j_model_file, ort_session

import numpy as np


class EncoderDecoderOrt:
    def __init__(self, repo: str, max_new_tokens: int = 256):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(inference4j_model_file(repo, "tokenizer.json")))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        config = json.loads(inference4j_model_file(repo, "config.json").read_text())
        self.start = config["decoder_start_token_id"]
        eos = config["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.input_eos = next(iter(self.eos))
        self.max_new_tokens = max_new_tokens
        self.encoder = ort_session(inference4j_model_file(repo, "encoder_model.onnx"))
        self.decoder = ort_session(inference4j_model_file(repo, "decoder_model.onnx"))
        self.decoder_with_past = ort_session(inference4j_model_file(repo, "decoder_with_past_model.onnx"))
        self.first_outputs = [o.name for o in self.decoder.get_outputs()]
        self.past_outputs = [o.name for o in self.decoder_with_past.get_outputs()]

    def generate(self, text: str):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids + [self.input_eos]
        input_ids = np.array([ids], dtype=np.int64)
        mask = np.ones_like(input_ids)
        hidden = self.encoder.run(["last_hidden_state"], {"input_ids": input_ids, "attention_mask": mask})[0]
        step = dict(zip(self.first_outputs, self.decoder.run(None, {
            "input_ids": np.array([[self.start]], dtype=np.int64),
            "encoder_attention_mask": mask,
            "encoder_hidden_states": hidden})))
        cross = {k.replace("present.", "past_key_values."): v for k, v in step.items() if ".encoder." in k}
        past = {k.replace("present.", "past_key_values."): v for k, v in step.items() if ".decoder." in k}
        logits = step["logits"]
        generated = []
        for i in range(self.max_new_tokens):
            token = int(np.argmax(logits[0, -1]))
            if token in self.eos:
                break
            generated.append(token)
            if i == self.max_new_tokens - 1:
                break
            out = dict(zip(self.past_outputs, self.decoder_with_past.run(None, {
                "input_ids": np.array([[token]], dtype=np.int64),
                "encoder_attention_mask": mask, **cross, **past})))
            past = {k.replace("present.", "past_key_values."): v for k, v in out.items() if k != "logits"}
            logits = out["logits"]
        return self.tokenizer.decode(generated, skip_special_tokens=True), len(ids), len(generated)


class DecoderOnlyOrt:
    def __init__(self, repo: str, max_new_tokens: int):
        from transformers import GPT2TokenizerFast
        self.tokenizer = GPT2TokenizerFast(vocab_file=str(inference4j_model_file(repo, "vocab.json")),
                                           merges_file=str(inference4j_model_file(repo, "merges.txt")))
        config = json.loads(inference4j_model_file(repo, "config.json").read_text())
        eos = config["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.max_new_tokens = max_new_tokens
        self.session = ort_session(inference4j_model_file(repo, "model.onnx"))
        inputs = {i.name: i for i in self.session.get_inputs()}
        self.layers = sum(1 for n in inputs if n.startswith("past_key_values.") and n.endswith(".key"))
        shape = inputs["past_key_values.0.key"].shape
        self.empty = np.zeros((1, shape[1], 0, shape[3]), dtype=np.float32)
        self.has_position_ids = "position_ids" in inputs
        self.outputs = [o.name for o in self.session.get_outputs()]
        self.present = [n for n in self.outputs if n.startswith("present.")]

    def _feed(self, ids, start, past):
        feed = {"input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.ones((1, start + len(ids)), dtype=np.int64), **past}
        if self.has_position_ids:
            feed["position_ids"] = np.arange(start, start + len(ids), dtype=np.int64)[None]
        return feed

    def generate(self, text: str):
        ids = self.tokenizer(text)["input_ids"]
        past = {f"past_key_values.{i}.{kv}": self.empty for i in range(self.layers) for kv in ("key", "value")}
        length = 0
        if len(ids) > 1:  # prefill all but the last prompt token, cache outputs only
            out = self.session.run(self.present, self._feed(ids[:-1], 0, past))
            past = {n.replace("present.", "past_key_values."): v for n, v in zip(self.present, out)}
            length = len(ids) - 1
        token, generated = ids[-1], []
        for i in range(self.max_new_tokens + 1):
            out = dict(zip(self.outputs, self.session.run(None, self._feed([token], length, past))))
            past = {n.replace("present.", "past_key_values."): out[n] for n in self.present}
            length += 1
            token = int(np.argmax(out["logits"][0, -1]))
            if token in self.eos:
                break
            generated.append(token)
            if len(generated) == self.max_new_tokens:
                break
        return self.tokenizer.decode(generated), len(ids), len(generated)


def run_generation(*, model_name, repo, task_type, load_fn, generate_fn, input_description, framework,
                   pin_torch=False):
    """Times generate_fn(model) -> (text, prompt_tokens, generated_tokens) and records the output on the result."""
    from harness import create_parser, finish, pin_torch_threads, run_benchmark
    parser = create_parser(f"Benchmark {model_name} ({framework})")
    args = parser.parse_args()
    if pin_torch:
        pin_torch_threads()
    result = run_benchmark(
        model_name=model_name,
        inference4j_model_id=repo,
        task_type=task_type,
        load_fn=load_fn,
        infer_fn=generate_fn,
        input_description=input_description,
        warmup=args.warmup,
        warmup_seconds=args.warmup_seconds,
        runs=args.runs,
        device="cpu",
        framework=framework,
    )
    text, prompt_tokens, generated = generate_fn(load_fn())
    result.output_metrics = {"generated_tokens": generated, "prompt_tokens": prompt_tokens, "output_text": text}
    print(f"\n  Verification: {generated} tokens: {text!r} -> {'PASS' if generated > 0 and text.strip() else 'FAIL'}")
    finish(result, args)


def hf_seq2seq(source: str, prefix: str = ""):
    """Loader and greedy generate function for a transformers encoder-decoder model (num_beams=1)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    def load():
        return AutoTokenizer.from_pretrained(source), AutoModelForSeq2SeqLM.from_pretrained(source).eval()

    def generate(bundle, text, max_new_tokens=256):
        tokenizer, model = bundle
        enc = tokenizer(prefix + text, return_tensors="pt")
        with torch.inference_mode():
            out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens)
        tokens = out[0, 1:]  # drop decoder_start_token_id
        generated = sum(1 for t in tokens.tolist() if t not in (tokenizer.eos_token_id, tokenizer.pad_token_id))
        return tokenizer.decode(tokens, skip_special_tokens=True), enc["input_ids"].shape[1], generated

    return load, generate
