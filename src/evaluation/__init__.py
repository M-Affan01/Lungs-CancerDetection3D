"""How accurate is the program? Test it on real CT slices whose tumours were drawn
by experts (Medical Segmentation Decathlon, Task 06 Lung).

    py -m src.evaluation.build_dataset     # 1. download scans, cut test pictures
    py -m src.evaluation.evaluate          # 2. run steps 1-8 on every picture, score

The results go to output/evaluation/ and into the PDF report.
"""
