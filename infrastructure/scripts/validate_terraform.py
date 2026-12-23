# -*- coding: utf-8 -*-
"""Статическая проверка Terraform HCL (скобки, модули, ссылки, безопасность)."""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_balanced_braces(text: str) -> bool:
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not in_str


def validate_all(infra_root: str = ROOT) -> list:
    errors = []
    tf_files = []
    for dirpath, _, filenames in os.walk(infra_root):
        for fn in filenames:
            if fn.endswith(".tf"):
                tf_files.append(os.path.join(dirpath, fn))

    if not tf_files:
        return ["No .tf files found"]

    for fp in sorted(tf_files):
        rel = os.path.relpath(fp, infra_root)
        with open(fp, "r", encoding="utf-8") as f:
            content = f.read()

        if not check_balanced_braces(content):
            errors.append(f"{rel}: unbalanced braces or quotes")

        # Проверка путей module source
        for m in re.finditer(r'source\s*=\s*"(\.\.?/[^"]+)"', content):
            target = os.path.normpath(os.path.join(os.path.dirname(fp), m.group(1)))
            if not os.path.isdir(target):
                errors.append(f"{rel}: missing module source directory '{m.group(1)}'")

        # Проверка отсутствия захардкоженных ключей
        if re.search(r'(secret_key|access_key)\s*=\s*"[A-Za-z0-9+/=]{16,}"', content):
            errors.append(f"{rel}: possible hardcoded access/secret key")

    # Проверка обязательных модулей и окружений
    required_dirs = [
        "modules/network",
        "modules/kubernetes",
        "modules/storage",
        "modules/monitoring",
        "environments/staging",
        "environments/production",
    ]
    for rd in required_dirs:
        p = os.path.join(infra_root, rd)
        if not os.path.isfile(os.path.join(p, "main.tf")):
            errors.append(f"Missing required {rd}/main.tf")

    # Проверка наличия remote state backend и требуемой версии Terraform >= 1.6.0
    for env in ("staging", "production"):
        bf = os.path.join(infra_root, "environments", env, "backend.tf")
        if not os.path.isfile(bf):
            errors.append(f"Missing backend.tf for {env}")
        else:
            with open(bf, "r", encoding="utf-8") as f:
                txt = f.read()
                if 'backend "s3"' not in txt:
                    errors.append(f"environments/{env}/backend.tf missing s3 remote backend")
                if ">= 1.6.0" not in txt:
                    errors.append(f"environments/{env}/backend.tf must require Terraform >= 1.6.0")
        mf = os.path.join(infra_root, "environments", env, "main.tf")
        with open(mf, "r", encoding="utf-8") as f:
            mtxt = f.read()
            if 'provider "helm"' not in mtxt:
                errors.append(f"environments/{env}/main.tf missing helm provider configuration")
            if "depends_on = [module.kubernetes]" not in mtxt:
                errors.append(f"environments/{env}/main.tf monitoring must depend on kubernetes")

    return errors


def main():
    errs = validate_all(ROOT)
    if errs:
        print("Terraform validation FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    tf_count = sum(
        1 for dp, _, fns in os.walk(ROOT) for fn in fns if fn.endswith(".tf")
    )
    print(f"Terraform static validation PASSED ({tf_count} .tf files checked)")


if __name__ == "__main__":
    main()
