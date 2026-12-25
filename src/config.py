import copy
import os
from typing import Any

from .instruction_preset import InstructionPreset
from .response_transform import Pattern
from .template_resolver import TemplateResolver
from .utilities import merge_dicts
from .yaml_config import yaml


def character_file(path: str) -> str:
    """Return the character's YAML file, given the file or its directory."""
    if os.path.isdir(path):
        name = os.path.basename(os.path.normpath(path))
        return os.path.join(path, f"{name}.yml")
    return path


class Config:
    """A character's settings and prompts, resolved from its YAML files.

    The files are layered through `extends`, then the selected model's profile
    and the overrides go on top, and templates are rendered with the
    conversation's memories and vars."""

    def __init__(
        self,
        path: str,
        *,
        model: str | None = None,
        overrides: dict[str, Any] | None = None,
        memories: list[str] | None = None,
        vars: dict[str, Any] | None = None,
    ) -> None:
        self.path = character_file(path)
        self.dir = os.path.dirname(self.path)
        self._extend_dirs: list[str] = []
        with open(self.path) as file:
            data = self._extend(yaml.load(file), self.dir)
        self._models = _load_models(data.pop("models", None))
        self.model_key: str | None = model or self._models.get("default")
        profile = self._model_profile(self.model_key) if self.model_key else {}
        self._unresolved = merge_dicts(merge_dicts(data, profile), overrides or {})
        self._overrides: dict[str, Any] = {}
        self._template_vars = {"memories": memories or [], "vars": vars or {}}
        self._resolve()

    def with_overrides(self, overrides: dict[str, Any]) -> Config:
        """Return a copy with the overrides layered on top."""
        config = copy.copy(self)
        config._overrides = merge_dicts(self._overrides, overrides)
        config._resolve()
        return config

    @property
    def model_keys(self) -> list[str]:
        return list(self._models["models"])

    @property
    def character_name(self) -> str:
        return self._data["character_name"]

    @property
    def user_name(self) -> str:
        return self._data.get("user_name", "User")

    @property
    def images_dir(self) -> str:
        return os.path.join(self.dir, "images")

    @property
    def system_prompt(self) -> str:
        return self._data["system_prompt"]

    @property
    def reinforcement_prompt(self) -> str | None:
        return self._data.get("reinforcement_prompt")

    @property
    def continue_prompt(self) -> str | None:
        return self._data.get("continue_prompt")

    @property
    def scene_prompt(self) -> str | None:
        return self._data.get("scene_prompt")

    @property
    def btw_prompt(self) -> str | None:
        return self._data.get("btw_prompt")

    @property
    def feedback_prompt(self) -> str | None:
        return self._data.get("feedback_prompt")

    @property
    def api_params(self) -> dict[str, Any]:
        return self._data.get("api_params") or {}

    @property
    def model(self) -> str:
        return _require_model(self.api_params, "api_params")

    @property
    def alt_api_params(self) -> dict[str, Any]:
        """Return the api_params with the reasoning effort set to alt_effort, if any."""
        params = self.api_params
        effort = self._data.get("alt_effort")
        if not effort:
            return params
        reasoning = {**params.get("reasoning", {}), "effort": effort}
        return {**params, "reasoning": reasoning}

    @property
    def response_patterns(self) -> list[Pattern]:
        raw = self._data.get("transform_patterns", [])
        return [
            Pattern(p["pattern"], p.get("replacement"), p.get("notify")) for p in raw
        ]

    @property
    def required_response_tags(self) -> set[str]:
        return set(self._data.get("require_tags", []))

    @property
    def post_process_prompt(self) -> str | None:
        return self._post_process.get("prompt")

    @property
    def post_process_feedback_prompt(self) -> str | None:
        return self._post_process.get("feedback_prompt")

    @property
    def post_process_drafts(self) -> int:
        """Drafts the editor will see, or one when no editor is configured."""
        if not self.post_process_prompt:
            return 1
        return max(1, int(self._post_process.get("drafts", 1)))

    @property
    def post_process_params(self) -> dict[str, Any]:
        return self._post_process.get("api_params") or {}

    @property
    def post_process_model(self) -> str:
        return _require_model(self.post_process_params, "post_process.api_params")

    @property
    def post_process_supports_images(self) -> bool:
        return bool(self._post_process.get("supports_images", True))

    @property
    def instruction_presets(self) -> dict[str, InstructionPreset]:
        return InstructionPreset.from_dict(self._data.get("instruction_presets", {}))

    @property
    def book_path(self) -> str | None:
        path = self._data.get("book_path")
        return os.path.join(self.dir, path) if path else None

    @property
    def book_postscript(self) -> str | None:
        return self._data.get("book_postscript")

    def candidates(self, scope: str | None = None) -> list[dict[str, Any]]:
        """Return the candidates under `scope` or the root, resolving model keys."""
        block = (self._data.get(scope) or {}) if scope else self._data
        return [
            self._model_profile(candidate) if isinstance(candidate, str) else candidate
            for candidate in block.get("candidates") or []
        ]

    @property
    def _post_process(self) -> dict[str, Any]:
        return self._data.get("post_process", {})

    def _extend(self, data: dict[str, Any], base_dir: str) -> dict[str, Any]:
        if isinstance(data.get("models"), str):
            data["models"] = os.path.join(base_dir, data["models"])
        extends = data.pop("extends", None)
        if not extends:
            return data
        path = os.path.join(base_dir, extends)
        self._extend_dirs.append(os.path.dirname(path))
        with open(path) as file:
            base_data = self._extend(yaml.load(file), os.path.dirname(path))
        return merge_dicts(base_data, data)

    def _model_profile(self, key: str) -> dict[str, Any]:
        if key not in self._models["models"]:
            raise ValueError(f"Unknown model: {key}")
        return self._models["models"][key] or {}

    def _resolve(self) -> None:
        data = merge_dicts(self._unresolved, self._overrides)
        resolver = TemplateResolver(self.dir, self._search_dirs(data))
        self._data = resolver.resolve(data, self._template_vars)

    def _search_dirs(self, data: dict[str, Any]) -> list[str]:
        dirs = [os.path.join(d, "content") for d in [self.dir, *self._extend_dirs]]
        if shared_dir := data.get("shared_dir"):
            dirs.append(os.path.join(self.dir, shared_dir))
        return dirs


def _load_models(path: str | None) -> dict[str, Any]:
    if not path:
        return {"models": {}}
    with open(path) as file:
        data = yaml.load(file) or {}
    defaults = data.pop("defaults", None) or {}
    data["models"] = {
        key: merge_dicts(defaults, profile or {})
        for key, profile in (data.get("models") or {}).items()
    }
    if data.get("default") and data["default"] not in data["models"]:
        raise ValueError(f"Default model is not in {path}: {data['default']}")
    return data


def _require_model(params: dict[str, Any], key: str) -> str:
    if not params.get("model"):
        raise ValueError(f"{key}.model is not set")
    return params["model"]
