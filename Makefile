
# Format Python code using black
python-format:
	black --config pyproject.toml src/ tests/ docs/source/ scripts/


# Export JSON schemas
CALIBRATION_SCHEMAS = PhenomenologicalGainXds AntennaGainXds TroposphericGainXds OpacityXds BandpassXds LeakageXds DelayXds AntennaPositionsXds FringeFitXds IonosphereXds

schema-export:
	@for schema in VisibilityXds SpectrumXds ImageXds; do \
		PYTHONPATH=src python scripts/export_schema.py $$schema schemas/$$schema.json; \
	done
	@mkdir -p schemas/calibration
	@for schema in $(CALIBRATION_SCHEMAS); do \
		PYTHONPATH=src python scripts/export_schema.py $$schema schemas/calibration/$$schema.json; \
	done
