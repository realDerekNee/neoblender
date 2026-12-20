"""CPU checks for the post-fence ledger. These fixtures are never film evidence."""

from counts13 import check, parse
import unittest


class Counts(unittest.TestCase):
    def setUp(self):
        self.rows = [
            "gpu_done guide 2 1 2 4 0 2=2",
            "gpu_done observed 4 2 8 26 0 1=6 10=2",
            "gpu_done repairs 4 2 1 10 0 10=1",
        ]
        self.budget = dict(keys=1, observed=26, guide=4, repairs=10)

    def test_dont_count_unvisited_repair_lanes(self):
        self.assertEqual(check(parse(self.rows), self.budget)["total"], 40)

    def test_wrong_assignment_even_with_identical_grand_total(self):
        self.rows[1] = "gpu_done observed 4 2 8 26 2 1=5 2=1 9=1 10=1"
        self.assertFalse(check(parse(self.rows), self.budget)["matched"])

    def test_read_measured_counts_when_scheduler_overstates(self):
        self.budget["observed"] = 80
        result = check(parse(self.rows), self.budget)
        self.assertEqual(result["total"], 40)
        self.assertFalse(result["matched"])

    def test_missing_or_malformed_readback(self):
        with self.assertRaises(AssertionError):
            check(parse(self.rows[2:]), self.budget)
        self.rows[1] = "gpu_done observed 4 2 8 26 0 1=6 9=2"
        with self.assertRaises(AssertionError):
            check(parse(self.rows), self.budget)


if __name__ == "__main__":
    unittest.main()
