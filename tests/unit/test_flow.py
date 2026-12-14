"""Checks that the Prefect flow is wired correctly (imports, retries, notification hooks) without running it."""
from data_pipeline.flow import clean_fires, data_pipeline, load_weather, setup_cells, setup_firms


# The flow has a name and both Discord hooks attached.
def test_flow_has_hooks():
    assert data_pipeline.name == "firewatch-data-pipeline"
    assert data_pipeline.on_completion_hooks and data_pipeline.on_failure_hooks


# Steps that read files from disk retry on failure.
def test_ingest_tasks_retry():
    for t in (setup_firms, setup_cells, load_weather, clean_fires):
        assert t.retries >= 2
