"""VOC defaults over the unchanged shared single/multi-GPU inference and metrics."""
from pathlib import Path
import sys

VOC = Path(__file__).resolve().parent
sys.path.insert(0, str(VOC.parent/'evaluation'))
from evaluate_lora import main

if __name__ == '__main__':
    sys.argv[1:1] = ['--project-root', str(VOC), '--data-root', str(VOC/'data'),
                     '--task', 'detection', '--sources', 'VOC2007',
                     '--prompt-version', 'categories', '--output-dir', str(VOC/'outputs/test')]
    main()
