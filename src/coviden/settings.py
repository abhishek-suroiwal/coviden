"""Kedro settings. See https://docs.kedro.org/en/stable/."""

CONFIG_LOADER_ARGS = {
    "base_env": "base",
    "default_run_env": "local",
    # An environment such as conf/demo only lists what it changes.
    "merge_strategy": {"parameters": "soft"},
}
