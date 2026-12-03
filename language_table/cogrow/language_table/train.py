"""Standalone entry for Language Table training."""
import sys

from cogrow_core.training import language_table

if __name__ == "__main__":
    language_table.main()
else:
    sys.modules[__name__] = language_table
