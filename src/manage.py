#!/usr/bin/env python
"""Herramienta de Django. Se lanza desde src/:  python manage.py runserver"""
import os
import sys
from pathlib import Path


def main():
    # El algoritmo vive en src/utils/algoritmo: se añade src/utils a la ruta para que Django lo encuentre
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'utils'))
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
    from django.core.management import execute_from_command_line
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()
