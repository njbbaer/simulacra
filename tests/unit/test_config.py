from textwrap import dedent

import pytest

from src.config import Config
from src.yaml_config import yaml


@pytest.fixture
def config_fs(fs):
    fs.create_dir("/test")
    with open("/test/alice.yml", "w") as f:
        yaml.dump(
            {
                "character_name": "Alice",
                "api_params": {"model": "test/model"},
                "system_prompt": "You are {{ character_name }}.",
            },
            f,
        )
    return fs


@pytest.fixture
def config(config_fs) -> Config:  # noqa: ARG001
    return Config("/test/alice.yml")


class TestExtends:
    def test_inherits_base_values(self, fs):
        fs.create_file(
            "/base.yml",
            contents=dedent("""
                api_params:
                  model: base/model
                require_tags:
                  - tag_a
                shared_field: from_base
            """),
        )
        fs.create_file(
            "/test/context.yml",
            contents=dedent("""
                extends: ../base.yml
                character_name: Alice
                api_params:
                  model: test/model
            """),
        )
        config = Config("/test/context.yml")
        assert config.model == "test/model"
        assert config._data["shared_field"] == "from_base"
        assert config.required_response_tags == {"tag_a"}
        assert "extends" not in config._data

    def test_chained_extends(self, fs):
        fs.create_file(
            "/shared/root.yml",
            contents=dedent("""
                api_params:
                  model: root/model
                root_field: from_root
            """),
        )
        fs.create_file(
            "/parent/parent.yml",
            contents=dedent("""
                extends: ../shared/root.yml
                character_name: Alice
                parent_field: from_parent
            """),
        )
        fs.create_file(
            "/test/context.yml",
            contents=dedent("""
                extends: ../parent/parent.yml
                parent_field: overridden
            """),
        )
        config = Config("/test/context.yml")
        assert config.character_name == "Alice"
        assert config._data["root_field"] == "from_root"
        assert config._data["parent_field"] == "overridden"

    def test_inherits_extended_content_dirs(self, fs):
        fs.create_file("/parent/content/doc.md", contents="parent doc")
        fs.create_file("/parent/content/shadowed.md", contents="from parent")
        fs.create_file("/test/content/shadowed.md", contents="from child")
        fs.create_file(
            "/parent/parent.yml",
            contents=dedent("""
                character_name: Alice
                api_params:
                  model: test/model
            """),
        )
        fs.create_file(
            "/test/context.yml",
            contents=dedent("""
                extends: ../parent/parent.yml
                system_prompt: "{{ load_string('doc.md') }}"
                other_prompt: "{{ load_string('shadowed.md') }}"
            """),
        )
        config = Config("/test/context.yml")
        assert config.system_prompt == "parent doc"
        assert config._data["other_prompt"] == "from child"

    def test_accepts_the_character_directory(self, fs):
        fs.create_file(
            "/chars/alice/alice.yml",
            contents="character_name: Alice\napi_params:\n  model: m\n",
        )
        assert Config("/chars/alice").path == "/chars/alice/alice.yml"


class TestTemplateResolution:
    def test_resolves_templates_with_config_values(self, config):
        assert config.system_prompt == "You are Alice."

    def test_provides_conversation_vars_and_memories(self, config_fs):  # noqa: ARG002
        overrides = {"system_prompt": "{{ vars.mood }}, {{ memories | join(',') }}"}
        config = Config(
            "/test/alice.yml",
            overrides=overrides,
            memories=["met"],
            vars={"mood": "happy"},
        )
        assert config.system_prompt == "happy, met"

    def test_provides_the_model_to_templates(self, config_fs):  # noqa: ARG002
        overrides = {"system_prompt": "Model: {{ api_params.model }}"}
        config = Config("/test/alice.yml", overrides=overrides)
        assert config.system_prompt == "Model: test/model"


class TestModel:
    def test_extending_file_overrides_model(self, fs):
        fs.create_dir("/test")
        with open("/test/base.yml", "w") as f:
            yaml.dump(
                {
                    "character_name": "Alice",
                    "api_params": {"model": "base/model", "temperature": 0.5},
                },
                f,
            )
        with open("/test/child.yml", "w") as f:
            child = {"extends": "base.yml", "api_params": {"model": "child/model"}}
            yaml.dump(child, f)
        config = Config("/test/child.yml")
        assert config.model == "child/model"
        assert config.api_params["temperature"] == 0.5  # Siblings survive the merge

    def test_empty_post_process_params_name_the_missing_model(self, config_fs):  # noqa: ARG002
        overrides = {"post_process": {"prompt": "Edit.", "api_params": None}}
        config = Config("/test/alice.yml", overrides=overrides)
        with pytest.raises(ValueError, match=r"^post_process\.api_params\.model "):
            _ = config.post_process_model


class TestModels:
    @pytest.fixture
    def models_fs(self, fs):
        fs.create_file(
            "/shared/models.yml",
            contents=dedent("""
                default: opus
                defaults:
                  alt_effort: high
                models:
                  opus:
                    api_params:
                      model: claude/opus
                  argon:
                    alt_effort: null
                    api_params:
                      model: google/argon
                    post_process:
                      api_params:
                        model: google/argon
            """),
        )
        fs.create_file(
            "/shared/base.yml",
            contents=dedent("""
                models: models.yml
                api_params:
                  reasoning:
                    effort: low
                post_process:
                  api_params:
                    model: claude/opus
            """),
        )
        fs.create_file(
            "/chars/alice/alice.yml",
            contents="extends: ../../shared/base.yml\ncharacter_name: Alice\n",
        )
        return fs

    def test_resolves_models_file_from_the_declaring_file(self, models_fs):  # noqa: ARG002
        config = Config("/chars/alice/alice.yml")
        assert config.model_key == "opus"
        assert config.model == "claude/opus"
        assert config.api_params["reasoning"] == {"effort": "low"}
        assert config.model_keys == ["opus", "argon"]

    def test_layers_the_selected_model(self, models_fs):  # noqa: ARG002
        config = Config("/chars/alice/alice.yml", model="argon")
        assert config.model == "google/argon"
        assert config.post_process_model == "google/argon"

    def test_overrides_beat_the_model(self, models_fs):  # noqa: ARG002
        overrides = {"api_params": {"model": "other"}}
        config = Config("/chars/alice/alice.yml", overrides=overrides)
        assert config.model == "other"

    def test_defaults_merge_under_each_model(self, models_fs):  # noqa: ARG002
        assert Config("/chars/alice/alice.yml").alt_api_params["reasoning"] == {
            "effort": "high"
        }
        argon = Config("/chars/alice/alice.yml", model="argon")
        assert argon.alt_api_params["reasoning"] == {"effort": "low"}

    def test_rejects_an_unknown_model(self, models_fs):  # noqa: ARG002
        with pytest.raises(ValueError, match="Unknown model: retired"):
            Config("/chars/alice/alice.yml", model="retired")


class TestWithOverrides:
    def test_override_replaces_value_in_a_copy(self, config):
        copy = config.with_overrides({"api_params": {"model": "other/model"}})
        assert copy.model == "other/model"
        assert config.model == "test/model"

    def test_override_merges_into_nested_block(self, config_fs):  # noqa: ARG002
        overrides = {"post_process": {"prompt": "Edit.", "api_params": {"top_p": 1}}}
        config = Config("/test/alice.yml", overrides=overrides)
        copy = config.with_overrides(
            {"post_process": {"api_params": {"model": "editor/model"}}}
        )
        assert copy.post_process_prompt == "Edit."
        assert copy.post_process_params == {"top_p": 1, "model": "editor/model"}

    def test_overrides_apply_before_dependent_templates(self, config):
        assert config.with_overrides({"character_name": "Bob"}).system_prompt == (
            "You are Bob."
        )

    def test_overrides_accumulate(self, config):
        copy = config.with_overrides({"api_params": {"top_p": 1}}).with_overrides(
            {"api_params": {"model": "other/model"}}
        )
        assert copy.api_params == {"model": "other/model", "top_p": 1}


class TestPostProcessDrafts:
    def test_is_one_without_an_editor_prompt(self, config_fs):  # noqa: ARG002
        config = Config("/test/alice.yml", overrides={"post_process": {"drafts": 3}})
        assert config.post_process_drafts == 1

    def test_is_at_least_one(self, config_fs):  # noqa: ARG002
        overrides = {"post_process": {"prompt": "Edit.", "drafts": 0}}
        config = Config("/test/alice.yml", overrides=overrides)
        assert config.post_process_drafts == 1
