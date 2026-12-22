"""Run the steps without the GUI: used by "Run all", the report and the tests.

    results = run_steps(load(path))                 # every step, default settings
    results = run_steps(results, params={3: {...}})  # with chosen settings
"""

from src.steps import STEPS, step1_load_image


def default_params(module):
    return {param["name"]: param["default"] for param in getattr(module, "PARAMS", [])}


def run_step(number, results, params=None):
    """Run one step (if its results are missing) and add them to `results`."""
    module = STEPS[number - 1]["module"]
    if module is None or number == 1:
        return results
    if all(name in results for name in module.PRODUCES):
        return results
    if getattr(module, "PARAMS", None):
        chosen = {**default_params(module), **(params or {})}
        results.update(module.run(results, chosen))
    else:
        results.update(module.run(results))
    return results


def run_steps(results, params=None, last=None, on_step=None):
    """Run steps 2..last in order. params: {step number: settings}.

    on_step(number) is called after each step (e.g. to update a progress bar).
    """
    params = params or {}
    last = last or len(STEPS)
    for step in STEPS[1:last]:
        run_step(step["number"], results, params.get(step["number"]))
        if on_step:
            on_step(step["number"])
    return results


def analyse(path, params=None):
    """Load an image file and run the whole pipeline on it."""
    return run_steps(step1_load_image.load(path), params)
