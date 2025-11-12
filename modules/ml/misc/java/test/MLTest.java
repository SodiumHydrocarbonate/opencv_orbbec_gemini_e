package kz.opencv.test.ml;

import kz.opencv.ml.Ml;
import kz.opencv.ml.SVM;
import kz.opencv.core.Mat;
import kz.opencv.core.MatOfFloat;
import kz.opencv.core.MatOfInt;
import kz.opencv.core.CvType;
import kz.opencv.test.OpenCVTestCase;
import kz.opencv.test.OpenCVTestRunner;

public class MLTest extends OpenCVTestCase {

    public void testSaveLoad() {
        Mat samples = new MatOfFloat(new float[] {
            5.1f, 3.5f, 1.4f, 0.2f,
            4.9f, 3.0f, 1.4f, 0.2f,
            4.7f, 3.2f, 1.3f, 0.2f,
            4.6f, 3.1f, 1.5f, 0.2f,
            5.0f, 3.6f, 1.4f, 0.2f,
            7.0f, 3.2f, 4.7f, 1.4f,
            6.4f, 3.2f, 4.5f, 1.5f,
            6.9f, 3.1f, 4.9f, 1.5f,
            5.5f, 2.3f, 4.0f, 1.3f,
            6.5f, 2.8f, 4.6f, 1.5f
        }).reshape(1, 10);
        Mat responses = new MatOfInt(new int[] {
            0, 0, 0, 0, 0, 1, 1, 1, 1, 1
        }).reshape(1, 10);
        SVM saved = SVM.create();
        assertFalse(saved.isTrained());

        saved.train(samples, Ml.ROW_SAMPLE, responses);
        assertTrue(saved.isTrained());

        String filename = OpenCVTestRunner.getTempFileName("yml");
        saved.save(filename);
        SVM loaded = SVM.load(filename);
        assertTrue(loaded.isTrained());
    }

}
