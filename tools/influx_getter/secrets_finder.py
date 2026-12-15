from pathlib import Path
import json

BASE_DIR = Path(__file__).parent.parent.parent # main DecisionSystemFeeder

SECRETS_PATHS_BASIC_PRIORITY_DICT = {
    1 : BASE_DIR / "tools/influx_getter/secrets.json",
    2 : BASE_DIR / "layer_1/config/secrets.json"
}

NECESSARY_FIELDS = ["Influx_Token",  "Influx_Username", "Influx_Password"]

def secrets_priority(custom_priority : list[int]) -> list[Path]:
    """
    To set priority of the specific path, it needs to be included in 
    SECRETS_PATH_BASIC_PRIORITY_DICT. To this function provide the numbers
    of the paths from this dict in the order of priority. You don't need 
    to set the whole list. Just list the order of priority of the first
    N paths, the next ones will be seeked for in the order from the dict.
    """
    priority_order = []
    for index in custom_priority:
        priority_order.append(SECRETS_PATHS_BASIC_PRIORITY_DICT.pop(index))
    priority_order += list(SECRETS_PATHS_BASIC_PRIORITY_DICT.values())
    return priority_order


def validate_secret_json(content : dict, return_only_boolean = False):
    necessary_fields = NECESSARY_FIELDS
    missing = []
    for n in necessary_fields:
        if n not in content.keys():
            if return_only_boolean:
                return False
            missing.append(n)
    if return_only_boolean:
        return True
    return {
        "validated" : True if len(missing) == 0 else False,
        "missing" : missing
    }

def find_secrets_json(secrets_paths_in_order: list[Path] = secrets_priority([]), 
                      verbose=True, interactive=True):
    chosen_secret = None
    chosen_secret_path = None
    for p in secrets_paths_in_order:
        if p.exists():
            with open(p, "r") as f:
                secrets = json.load(f)
            validation = validate_secret_json(secrets, False)
            if validation["validated"]:
                chosen_secret = secrets
                chosen_secret_path = p
                break
            else:
                if verbose:
                    print(f"[SECRETS FINDER] {p} is missing the following information: {validation["missing"]}")
                if interactive:
                    interactive_create_secrets(p, verbose)
                    return find_secrets_json(secrets_paths_in_order, verbose, interactive)
                continue
    assert chosen_secret is not None, "[SECRETS FINDER] There's no valid secret. Please add secrets.json " \
           f"in one of the following places:\n{[str(x) for x in SECRETS_PATHS_BASIC_PRIORITY_DICT.values()]}"
    if verbose:
        print(f"[SECRETS FINDER] Using secrets from {chosen_secret_path}")
    return chosen_secret

def interactive_create_secrets(path = SECRETS_PATHS_BASIC_PRIORITY_DICT[1], verbose=True):
    if path.exists():
        with open(path, "r") as f:
            secrets = json.load(f)
    else:
        secrets = {}
    for n in NECESSARY_FIELDS:
        if n not in secrets.keys():
            value = input(f"Provide value for {n}:\t")
            secrets[n] = value
    if verbose:
        print(f"[SECRETS FINDER] Saving {secrets} as {path}")
    with open(path, "w", encoding="utf-8") as f:
        secrets = json.dump(secrets, f)
    return secrets

print(find_secrets_json())