PROJECT_NAME := ImplicatureX
VENV_DIR := .venv
PYTHON_VERSION := 3.11

.PHONY: setup clean

setup:
	uv venv $(VENV_DIR) --python $(PYTHON_VERSION) --prompt $(PROJECT_NAME)
	uv pip install --python $(VENV_DIR) -e ".[dev]"
	$(VENV_DIR)/bin/python -m ipykernel install --user \
		--name "$(PROJECT_NAME)" \
		--display-name "Python ($(PROJECT_NAME))"

clean:
	rm -rf $(VENV_DIR)
