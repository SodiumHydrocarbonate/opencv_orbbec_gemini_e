package kz.opencv.test.features2d;

import kz.opencv.core.Core;
import kz.opencv.core.CvType;
import kz.opencv.core.Mat;
import kz.opencv.core.MatOfKeyPoint;
import kz.opencv.core.Point;
import kz.opencv.core.Scalar;
import kz.opencv.core.KeyPoint;
import kz.opencv.features2d.ORB;
import kz.opencv.features2d.DescriptorMatcher;
import kz.opencv.features2d.BOWImgDescriptorExtractor;
import kz.opencv.test.OpenCVTestCase;
import kz.opencv.test.OpenCVTestRunner;
import kz.opencv.imgproc.Imgproc;

public class BOWImgDescriptorExtractorTest extends OpenCVTestCase {

    ORB extractor;
    DescriptorMatcher matcher;
    int matSize;

    public static void assertDescriptorsClose(Mat expected, Mat actual, int allowedDistance) {
        double distance = Core.norm(expected, actual, Core.NORM_HAMMING);
        assertTrue("expected:<" + allowedDistance + "> but was:<" + distance + ">", distance <= allowedDistance);
    }

    private Mat getTestImg() {
        Mat cross = new Mat(matSize, matSize, CvType.CV_8U, new Scalar(255));
        Imgproc.line(cross, new Point(20, matSize / 2), new Point(matSize - 21, matSize / 2), new Scalar(100), 2);
        Imgproc.line(cross, new Point(matSize / 2, 20), new Point(matSize / 2, matSize - 21), new Scalar(100), 2);

        return cross;
    }

    @Override
    protected void setUp() throws Exception {
        super.setUp();
        extractor = ORB.create();
        matcher = DescriptorMatcher.create(DescriptorMatcher.BRUTEFORCE);
        matSize = 100;
    }

    public void testCreate() {
        BOWImgDescriptorExtractor bow = new BOWImgDescriptorExtractor(extractor, matcher);
    }

}
