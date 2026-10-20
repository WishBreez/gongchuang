#include "ring_locator.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

int main(int argc,char **argv) {
    cv::Mat image(720,1280,CV_8UC3,cv::Scalar(245,245,245));
    for(float value:{std::numeric_limits<float>::quiet_NaN(),
                     std::numeric_limits<float>::infinity(),1e30f}) {
        const auto invalid=make_detection(value,0,100,100,.9f);
        FitStats stats;
        assert(!fit_ring_center(image,invalid,stats));
        assert(distinct_boxes({invalid}).empty());
    }
    for(auto center:{cv::Point2f(0,0),cv::Point2f(1279,0),cv::Point2f(0,719),cv::Point2f(1279,719)}) {
        FitStats stats;
        fit_ring_center(image,make_detection(center.x-60,center.y-60,120,120,.9f),stats);
    }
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

    // Tracking measures the new image; it never promotes a stored coordinate.
    RingLocator tracker;
    assert(!tracker.track(image));
    assert(tracker.step(image,boxes,3).confirmed());
    const cv::Mat transform=(cv::Mat_<double>(2,3)<<1,0,5,0,1,3);
    cv::Mat moved;
    cv::warpAffine(image,moved,transform,image.size(),cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT,cv::Scalar(245,245,245));
    auto tracked=tracker.track(moved);
    assert(tracked && tracked->confirmed() && tracked->local_tracking);
    assert(tracked->raw_boxes==0 && tracked->roi_attempts==3);
    for(int i=0;i<3;++i)
        assert(cv::norm(tracked->rings[i].center-cv::Point2f(centers[i]+cv::Point(5,3)))<1.f);
    auto missing=moved.clone();
    cv::rectangle(missing,{centers[1].x-50,centers[1].y-50,120,120},
                  cv::Scalar(245,245,245),cv::FILLED);
    assert(!tracker.track(missing));
    auto reacquired=tracker.step(image,boxes,3);
    assert(reacquired.confirmed());
    assert(!tracker.track(cv::Mat(image.size(),CV_8UC3,cv::Scalar(245,245,245))));
    assert(tracker.step(image,boxes,3).confirmed());
    const cv::Mat jump=(cv::Mat_<double>(2,3)<<1,0,40,0,1,0);
    cv::warpAffine(image,moved,jump,image.size(),cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT,cv::Scalar(245,245,245));
    assert(!tracker.track(moved));
    std::cout<<"Current-frame tracking, missing ring, large jump and reacquisition: OK\n";

    // A stable sequence alternates YOLO seeds and measured ROIs, at most one
    // tracked image between detections. All three centers follow each image.
    RingLocator sequence_locator;
    int detections=0,tracking_frames=0;
    for(int frame=0;frame<20;++frame) {
        int dx=frame%8,dy=frame%4;
        const cv::Mat translation=(cv::Mat_<double>(2,3)<<1,0,dx,0,1,dy);
        cv::warpAffine(image,moved,translation,image.size(),cv::INTER_LINEAR,
                       cv::BORDER_CONSTANT,cv::Scalar(245,245,245));
        std::optional<LocateResult> current;
        if(frame%2) current=sequence_locator.track(moved);
        if(current) ++tracking_frames;
        else {
            std::vector<Detection> seeds;
            for(const auto &box:boxes)
                seeds.push_back(make_detection(box.box.x+dx,box.box.y+dy,
                                               box.box.width,box.box.height,box.score));
            current=sequence_locator.step(moved,seeds,3);++detections;
        }
        assert(current->confirmed());
        for(int i=0;i<3;++i)
            assert(cv::norm(current->rings[i].center-cv::Point2f(centers[i]+cv::Point(dx,dy)))<1.f);
    }
    assert(detections==10 && tracking_frames==10);
    std::cout<<"20-frame moving sequence: detections="<<detections<<" tracked="<<tracking_frames<<"\n";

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

    // Compare against known fractional centers, independent of either fitter.
    int fractional_valid=0;
    for(int i=0;i<24;++i) {
        cv::Point2f truth(120+(i%4)*.25f,120+(i/4)*.125f);
        cv::Mat fractional(240,240,CV_8UC3,cv::Scalar(235,235,235));
        for(int radius:{45,38,30,23})
            cv::circle(fractional,{cvRound(truth.x*16),cvRound(truth.y*16)},radius*16,
                       {30,30,30},2,cv::LINE_AA,4);
        if(i>=12) cv::GaussianBlur(fractional,fractional,{3,3},.6);
        FitStats stats;
        auto fitted=fit_ring_center(fractional,make_detection(70,70,100,100,.9f),stats);
        if(!fitted) continue;
        ++fractional_valid;
        assert(cv::norm(fitted->center-truth)<.15f);
    }
    assert(fractional_valid>=23);
    std::cout<<"Fractional center accuracy: "<<fractional_valid<<"/24 within 0.15 pixels\n";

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
