"""Local CSV smoke test. All rows are artificial and stay in a temporary directory."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collect_data
import server


class ImportTests(unittest.TestCase):
    def test_import_preview_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / 'example.csv'
            db = Path(folder) / 'market.sqlite'
            with patch.object(collect_data, 'CSV_DIR', folder), patch.object(collect_data, 'DB', str(db)), \
                 patch.object(server, 'DB', db), contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(server.status()['ready'])
                csv.write_text('header\ncolumns\ninvalid\n', encoding='gb18030')
                with self.assertRaises(SystemExit):
                    collect_data.main()
                self.assertFalse(db.exists())
                rows = [f'sz000001,示例,2025-01-{i:02},10,12,9,11,10,100' for i in range(1, 16)]
                csv.write_text('header\ncolumns\n' + '\n'.join(rows), encoding='gb18030')
                collect_data.main()
                status = server.status()
                self.assertEqual((status['stocks'], status['bars']), (1, 15))
                self.assertNotIn(folder, json.dumps(status))
                self.assertEqual(server.sample_image()['source_symbol'], '000001')
                before = db.read_bytes()
                with self.assertRaises(SystemExit):
                    collect_data.main()
                self.assertEqual(before, db.read_bytes())
