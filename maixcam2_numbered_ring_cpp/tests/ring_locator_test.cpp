#include "ring_locator.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc,char **argv) {
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(245,245,245));
    const cv::Point centers[3]={{230,330},{610,337},{990,342}};
    std::vector<Detection> boxes;
    for (int i=0;i<3;++i) {
        for (int radius:{45,39,32,25})
            cv::circle(image,centers[i],radius,cv::Scalar(15,15,15),2,cv::LINE_AA);
        cv::putText(image,std::to_string(i+1),centers[i]+cv::Point(-12,10),
                    cv::FONT_HERSHEY_SIMPLEX,.9,cv::Scalar(15,15,15),2);
        boxes.push_back(make_detection(centers[i].x-50,centers[i].y-50,100,100,.92f));
    }
    if (argc>1) cv::imwrite(argv[1],image);
    RingLocator locator;
    auto result=locator.step(image,boxes,3);
    if (!result.confirmed()) {
        std::cerr<<"not confirmed: rings="<<result.rings.size()<<" fits="<<result.ellipse_fits;
        for (auto &failure:result.roi_failures) std::cerr<<" "<<failure;
        std::cerr<<"\n";
        return 1;
    }
    assert(!result.yolo_fallback());
    for (int i=0;i<3;++i) {
        auto p=result.rings[result.numbered[i]].center;
        if (cv::norm(p-cv::Point2f(centers[i]))>1.5f) {
            std::cerr<<"center mismatch "<<i<<": "<<p<<"\n";
            return 2;
        }
    }
    auto center=result.center();
    assert(std::abs(center.x-centers[1].x)<=1);
    assert(std::abs(center.y-centers[1].y)<=2);
    assert(result.recognition_point()==center);
    std::cout<<"synthetic trio center="<<center<<" fits="<<result.ellipse_fits;
    for (int i=0;i<3;++i) {
        const auto &ring=result.rings[result.numbered[i]];
        std::cout<<" ring"<<(i+1)<<"="<<ring.center<<" outer="<<ring.model.outline_radius;
    }
    std::cout<<"\n";

    Ring fake=result.rings[result.numbered[2]];
    fake.diameter*=2;
    assert(!evaluate_triplet(result.rings[result.numbered[0]],
                             result.rings[result.numbered[1]],fake));
    fake=result.rings[result.numbered[2]];
    fake.center.y+=50;
    assert(!evaluate_triplet(result.rings[result.numbered[0]],
                             result.rings[result.numbered[1]],fake));

    // A higher-scored empty box cannot replace the three actual rings.
    auto with_false_box=boxes;
    with_false_box.push_back(make_detection(540,500,100,100,.99f));
    RingLocator false_box_locator;
    auto with_false_box_result=false_box_locator.step(image,distinct_boxes(with_false_box),4);
    assert(with_false_box_result.confirmed());
    assert(with_false_box_result.rings.size()==3);
    assert(!with_false_box_result.roi_failures.empty());

    // Two boxes are reported as rings only; after a confirmed frame, a
    // missing YOLO box is recovered only when its ring is still visible.
    RingLocator recovery_locator;
    assert(recovery_locator.step(image,boxes,3).confirmed());
    std::vector<Detection> two_boxes{boxes[0],boxes[2]};
    auto recovered=recovery_locator.step(image,two_boxes,2);
    assert(recovered.confirmed());
    assert(recovered.recovery_attempts==1 && recovered.recovery_hits==1);
    auto hidden=image.clone();
    cv::rectangle(hidden,cv::Rect(centers[1].x-55,centers[1].y-55,110,110),
                  cv::Scalar(245,245,245),cv::FILLED);
    auto occluded=recovery_locator.step(hidden,two_boxes,2);
    assert(!occluded.confirmed());
    assert(occluded.rings.size()==2);
    assert(!occluded.has_center());
    assert(occluded.recognition_point());
    auto occluded_midpoint=(occluded.rings[0].center+occluded.rings[1].center)*.5f;
    assert(cv::norm(cv::Point2f(*occluded.recognition_point())-occluded_midpoint)<1.f);

    // Middle YOLO box remains while its circular contour disappears: return
    // the raw box center, without claiming a geometry-confirmed triplet.
    RingLocator fallback_locator;
    auto fallback=fallback_locator.step(hidden,boxes,3);
    assert(!fallback.confirmed() && fallback.yolo_fallback());
    assert(fallback.rings.size()==2);
    assert(fallback.center()==centers[1]);
    assert(cv::norm(cv::Point2f(*fallback.recognition_point())-
                    (fallback.rings[0].center+fallback.rings[1].center)*.5f)<1.f);
    auto still_hidden=fallback_locator.step(hidden,boxes,3);
    assert(still_hidden.yolo_fallback() && still_hidden.center()==centers[1]);
    auto restored=fallback_locator.step(image,boxes,3);
    assert(restored.confirmed() && !restored.yolo_fallback());
    assert(std::abs(restored.center().x-centers[1].x)<=1);

    RingLocator temporary_miss_locator;
    assert(temporary_miss_locator.step(image,boxes,3).confirmed());
    auto temporary_miss=temporary_miss_locator.step(hidden,boxes,3);
    assert(!temporary_miss.confirmed() && temporary_miss.yolo_fallback());
    assert(temporary_miss.center()==centers[1]);
    assert(temporary_miss_locator.step(image,boxes,3).confirmed());

    auto off_axis=boxes;
    off_axis[1]=make_detection(centers[1].x-50,centers[1].y+90,100,100,.92f);
    RingLocator off_axis_locator;
    auto rejected=off_axis_locator.step(hidden,off_axis,3);
    assert(!rejected.has_center());

    auto hidden_right=image.clone();
    cv::rectangle(hidden_right,cv::Rect(centers[2].x-55,centers[2].y-55,110,110),
                  cv::Scalar(245,245,245),cv::FILLED);
    RingLocator right_locator;
    auto right_missing=right_locator.step(hidden_right,boxes,3);
    assert(!right_missing.has_center());

    cv::Mat ellipse_image(720,1280,CV_8UC3,cv::Scalar(245,245,245));
    cv::ellipse(ellipse_image,cv::Point(610,330),cv::Size(50,28),0,0,360,
                cv::Scalar(15,15,15),2,cv::LINE_AA);
    FitStats ellipse_stats;
    assert(!fit_ring_center(ellipse_image,make_detection(555,275,110,110,.9f),ellipse_stats));

    // Broken outer stroke is found from a concentric inner ellipse.
    cv::Mat dashed(240,240,CV_8UC3,cv::Scalar(245,245,245));
    for (int radius:{35,29,23})
        cv::circle(dashed,{120,120},radius,cv::Scalar(15,15,15),2,cv::LINE_AA);
    for (int angle=0;angle<360;angle+=12)
        cv::ellipse(dashed,{120,120},{46,46},0,angle,angle+8,
                    cv::Scalar(15,15,15),2,cv::LINE_AA);
    if (argc>2) cv::imwrite(argv[2],dashed);
    FitStats dashed_stats;
    auto dashed_fit=fit_ring_center(dashed,make_detection(70,70,100,100,.9f),dashed_stats);
    assert(dashed_fit);
    assert(cv::norm(dashed_fit->center-cv::Point2f(120,120))<2);
    assert(dashed_fit->outline_radius>40);
    std::cout<<"dashed center="<<dashed_fit->center
             <<" outer="<<dashed_fit->outline_radius
             <<" rings="<<dashed_fit->num_rings<<"\n";
    return 0;
}
