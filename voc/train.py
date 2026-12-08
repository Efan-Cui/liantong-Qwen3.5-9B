"""VOC defaults over the unchanged shared MS-SWIFT LoRA launcher."""
from pathlib import Path
import sys

VOC = Path(__file__).resolve().parent
sys.path.insert(0, str(VOC.parent/'tools'))
from launch_training import main

if __name__ == '__main__':
    # User arguments follow defaults, allowing data/output paths and all tuning options.
    sys.argv[1:1] = ['--project-root', str(VOC), '--data-root', str(VOC/'data'),
                     '--tasks', 'detection', '--sources', 'VOC2007',
                     '--prompt-version', 'categories', '--output-dir', str(VOC/'outputs/train')]
    main()
