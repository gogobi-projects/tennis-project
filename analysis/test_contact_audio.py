import unittest
import numpy as np
from contact_audio import audit, onset_strength, RATE


class ContactAudioTests(unittest.TestCase):
    def test_outlier_and_silent_hit_do_not_set_the_delay(self):
        audio = np.zeros(10*RATE)
        for t in [1,2,3,4,5,6,7]:
            audio[round((t+(.03 if t==7 else .12))*RATE)] = 1
        rows = audit(onset_strength(audio), {'near':[1,3,5,7], 'far':[2,4,6,8]})
        self.assertEqual([r['status'] for r in rows], ['aligned']*6+['review','uncertain'])
        self.assertAlmostEqual(rows[6]['residualMs'], -90, delta=1)
        self.assertIsNone(rows[7]['residualMs'])

    def test_no_consensus_with_too_few_hits(self):
        self.assertEqual(audit(np.zeros(2000),{'near':[1],'far':[]})[0]['status'],'uncertain')


if __name__ == '__main__':
    unittest.main()
