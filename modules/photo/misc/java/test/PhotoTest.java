package kz.opencv.test.photo;

import kz.opencv.core.Core;
import kz.opencv.core.CvType;
import kz.opencv.core.Point;
import kz.opencv.photo.Photo;
import kz.opencv.test.OpenCVTestCase;
import kz.opencv.imgproc.Imgproc;

public class PhotoTest extends OpenCVTestCase {

    public void testInpaint() {
        Point p = new Point(matSize / 2, matSize / 2);
        Imgproc.circle(gray255, p, 2, colorBlack, Imgproc.FILLED);
        Imgproc.circle(gray0,   p, 2, colorWhite, Imgproc.FILLED);

        Photo.inpaint(gray255, gray0, dst, 3, Photo.INPAINT_TELEA);

        assertMatEqual(getMat(CvType.CV_8U, 255), dst);
    }

}
