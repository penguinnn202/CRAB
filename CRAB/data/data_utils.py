import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
from transformers import AutoTokenizer, BertTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
logger = logging.getLogger(__name__)

@dataclass
class TaskInfo:
    task_name: str
    label_dict: Dict[str, int]
    num_labels: int
    train_file: Path
    valid_file: Path
    task_type: str
    class_label_dict: Optional[Dict[str, int]] = None

def _collect_tokenizer_load_kwargs(model_path: Path) -> Dict[str, str]:
    load_kwargs: Dict[str, str] = {}
    path_obj = Path(model_path)
    if not path_obj.exists():
        return load_kwargs
    candidate_dirs = [path_obj, path_obj / 'tokenizer', path_obj / 'Tokenizer', path_obj / 'Tokenizers']
    tokenizer_json_candidates = [candidate_dir / 'tokenizer.json' for candidate_dir in candidate_dirs]
    tokenizer_json_path: Optional[Path] = next((candidate for candidate in tokenizer_json_candidates if candidate.exists()), None)
    if tokenizer_json_path is None:
        try:
            tokenizer_json_path = next(path_obj.rglob('tokenizer.json'))
        except StopIteration:
            tokenizer_json_path = None
    if tokenizer_json_path is not None:
        load_kwargs['tokenizer_file'] = str(tokenizer_json_path)
    vocab_filenames = ['vocab.txt', 'vocab.json']
    merges_filenames = ['merges.txt', 'merge.txt']
    vocab_path: Optional[Path] = None
    merges_path: Optional[Path] = None
    for candidate_dir in candidate_dirs:
        if vocab_path is None:
            for vocab_name in vocab_filenames:
                candidate = candidate_dir / vocab_name
                if candidate.exists():
                    vocab_path = candidate
                    break
        if merges_path is None:
            for merges_name in merges_filenames:
                candidate = candidate_dir / merges_name
                if candidate.exists():
                    merges_path = candidate
                    break
        if vocab_path and merges_path:
            break
    if vocab_path is None:
        try:
            vocab_path = next(path_obj.rglob('vocab.txt'))
        except StopIteration:
            try:
                vocab_path = next(path_obj.rglob('vocab.json'))
            except StopIteration:
                vocab_path = None
    if merges_path is None:
        try:
            merges_path = next(path_obj.rglob('merges.txt'))
        except StopIteration:
            try:
                merges_path = next(path_obj.rglob('merge.txt'))
            except StopIteration:
                merges_path = None
    if vocab_path is not None:
        load_kwargs['vocab_file'] = str(vocab_path)
    if merges_path is not None:
        load_kwargs['merges_file'] = str(merges_path)
    return load_kwargs

def _read_tokenizer_class_hint(model_path: Path) -> Optional[str]:
    for file_name in ('tokenizer_config.json', 'config.json'):
        config_path = model_path / file_name
        if config_path.exists():
            try:
                with config_path.open('r', encoding='utf-8') as f:
                    config_json = json.load(f)
                hint = config_json.get('tokenizer_class') or config_json.get('tokenizer_type')
                if hint:
                    return str(hint)
            except (json.JSONDecodeError, OSError):
                pass
    return None

def build_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    tokenizer_path = Path(model_name_or_path)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_name_or_path}")
    config_file = tokenizer_path / 'config.json'
    if not config_file.exists():
        logger.warning("config.json not found; attempting tokenizer loading anyway.")
    tokenizer_load_kwargs = _collect_tokenizer_load_kwargs(tokenizer_path)
    tokenizer_hint = _read_tokenizer_class_hint(tokenizer_path)
    prefer_bert = True
    if tokenizer_hint is not None and 'bert' not in tokenizer_hint.lower():
        prefer_bert = False

    def _loader_wrapper(loader, *, use_fast: Optional[bool]=None) -> PreTrainedTokenizerBase:
        load_kwargs = dict(tokenizer_load_kwargs)
        if use_fast is not None:
            load_kwargs['use_fast'] = use_fast
        load_kwargs['local_files_only'] = True
        last_exc: Optional[Exception] = None
        for retry in range(2):
            try:
                return loader(model_name_or_path, **load_kwargs)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                last_exc = exc
                tokenizer_file = load_kwargs.pop('tokenizer_file', None)
                if tokenizer_file and retry == 0:
                    continue
                break
        if last_exc is not None:
            raise FileNotFoundError(f"Failed to load tokenizer from {model_name_or_path}: {last_exc}") from last_exc
        raise RuntimeError("Tokenizer loading failed unexpectedly.")
    tokenizer: PreTrainedTokenizerBase
    if prefer_bert:
        try:
            tokenizer = _loader_wrapper(BertTokenizer.from_pretrained)
        except (OSError, ValueError):
            pass
        else:
            model_max_length = getattr(tokenizer, 'model_max_length', None)
            if model_max_length is None or model_max_length > 512:
                tokenizer.model_max_length = 512
            return tokenizer
    try:
        tokenizer = _loader_wrapper(AutoTokenizer.from_pretrained, use_fast=True)
    except (OSError, ValueError):
        try:
            tokenizer = _loader_wrapper(AutoTokenizer.from_pretrained, use_fast=False)
        except (OSError, ValueError) as slow_exc:
            logger.error("Failed to load tokenizer: %s", slow_exc)
            raise
    model_max_length = getattr(tokenizer, 'model_max_length', None)
    if model_max_length is None or model_max_length > 512:
        tokenizer.model_max_length = 512
    return tokenizer
