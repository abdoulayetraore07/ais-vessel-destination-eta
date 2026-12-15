# Reference data

The hidden test labels: `private.parquet` (`sample_id`, `y_port`,
`y_hours`, `region`: A for ships seen in training, B for new ships).
`benchopt prepare` writes it to `$BENCHOPT_DATA_HOME/reference`, and
`tools/create_bundle.py` ships it here. Only the scoring program reads it.
