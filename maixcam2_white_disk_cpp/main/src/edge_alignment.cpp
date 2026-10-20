#include "edge_alignment.hpp"
#include "calibration_controls.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace {
constexpr float pi=3.14159265358979323846f;
float dot(cv::Point2f a,cv::Point2f b) {return a.dot(b);}
float angle(cv::Point2f a,cv::Point2f b) {return std::atan2(a.x*b.y-a.y*b.x,dot(a,b))*180/pi;}
void validate(const EdgeConfig &c) {
    if(c.tolerance<1 || c.tolerance>100 || c.blur<0 || c.blur>5 || c.close<0 || c.close>5 ||
       c.min_length_percent<5 || c.min_length_percent>80 || c.contrast<1 || c.contrast>30)
        throw std::runtime_error("invalid edge parameters");
    if(c.model) {
        const auto &m=*c.model;
        for(int i=0;i<3;++i)
            if(!std::isfinite(m.target[i]) || !std::isfinite(m.background[i]) || !std::isfinite(m.sigma[i]) ||
               m.sigma[i]<.5f || m.sigma[i]>100 || m.target[i]<(i==0?0:-150) || m.target[i]>(i==0?100:150) ||
               m.background[i]<(i==0?0:-150) || m.background[i]>(i==0?100:150))
                throw std::runtime_error("invalid Lab model");
        if(lab_region_distance(m.target,m.background,m.sigma)<2.5f)
            throw std::runtime_error("Lab samples overlap");
    }
}
cv::Vec3f sample_lab(const cv::Mat &m,cv::Point2f p) {
    const int x=std::clamp(int(std::lround(p.x)),0,m.cols-1),y=std::clamp(int(std::lround(p.y)),0,m.rows-1);
    return m.at<cv::Vec3f>(y,x);
}
float sample_mask(const cv::Mat &m,cv::Point2f p) {
    const int x=std::clamp(int(std::lround(p.x)),0,m.cols-1),y=std::clamp(int(std::lround(p.y)),0,m.rows-1);
    return m.at<uchar>(y,x);
}
using calibration_controls::text;
using calibration_controls::button;
const std::array<const char *,5> labels{{"TOLERANCE","SMOOTH","CLOSE","MIN LEN %","CONTRAST"}};
const std::array<int,5> maxima{{100,5,5,80,30}};
std::array<int,5> values(const EdgeConfig &c) {return {c.tolerance,c.blur,c.close,c.min_length_percent,c.contrast};}
cv::Mat region_mask(cv::Mat lab,const EdgeConfig &config) {
    if(lab.empty()) return {};
    if(!config.model) return cv::Mat::zeros(lab.size(),CV_8U);
    if(config.blur>0) cv::GaussianBlur(lab,lab,{2*config.blur+1,2*config.blur+1},0);
    auto mask=lab_region_mask(lab,*config.model,config.tolerance);
    if(config.close>0) cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE,{2*config.close+1,2*config.close+1}));
    return mask;
}
}

bool load_edge_config(const std::string &path,EdgeConfig &config) {
    if(!std::filesystem::exists(path)) {config=EdgeConfig{};return false;}
    cv::FileStorage f(path,cv::FileStorage::READ);
    if(!f.isOpened() || !f["version"].isInt() || (int(f["version"])!=1 && int(f["version"])!=2))
        throw std::runtime_error("invalid edge config version");
    EdgeConfig c;
    const std::array<const char *,4> keys{{"blur","close","min_length_percent","contrast"}};
    std::array<int *,4> fields{{&c.blur,&c.close,&c.min_length_percent,&c.contrast}};
    for(size_t i=0;i<keys.size();++i) {
        if(!f[keys[i]].isInt()) throw std::runtime_error("missing edge parameter");
        *fields[i]=int(f[keys[i]]);
    }
    if(int(f["version"])==1) {
        if(!f["low"].isInt() || !f["high"].isInt() || int(f["low"])<0 || int(f["high"])>255 || int(f["low"])>int(f["high"]))
            throw std::runtime_error("invalid legacy parameters");
    } else {
        if(!f["tolerance"].isInt()) throw std::runtime_error("missing Lab tolerance");
        c.tolerance=int(f["tolerance"]);
        auto vector=[&](const char *key) {
            const auto n=f[key];
            if(!n.isSeq() || n.size()!=3) throw std::runtime_error("missing Lab sample");
            cv::Vec3f value;
            for(int i=0;i<3;++i) {
                if(!n[i].isInt() && !n[i].isReal()) throw std::runtime_error("invalid Lab sample");
                value[i]=float(n[i]);
            }
            return value;
        };
        c.model=LabRegionModel{vector("target_lab"),vector("background_lab"),vector("sigma_lab")};
    }
    validate(c);config=c;return true;
}
void save_edge_config(const std::string &path,const EdgeConfig &config) {
    validate(config);
    if(!config.model) throw std::runtime_error("sample target and background first");
    const auto parent=std::filesystem::path(path).parent_path();
    if(!parent.empty()) std::filesystem::create_directories(parent);
    const auto temp=path+".tmp";
    try {
        cv::FileStorage f(temp,cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
        if(!f.isOpened()) throw std::runtime_error("cannot save edge config");
        f<<"version"<<2<<"tolerance"<<config.tolerance
         <<"blur"<<config.blur<<"close"<<config.close<<"min_length_percent"<<config.min_length_percent<<"contrast"<<config.contrast;
        const auto &m=*config.model;
        f<<"target_lab"<<"["<<m.target[0]<<m.target[1]<<m.target[2]<<"]"
         <<"background_lab"<<"["<<m.background[0]<<m.background[1]<<m.background[2]<<"]"
         <<"sigma_lab"<<"["<<m.sigma[0]<<m.sigma[1]<<m.sigma[2]<<"]";
        f.release();EdgeConfig check;load_edge_config(temp,check);
        std::filesystem::rename(temp,path);
    } catch(...) {std::error_code e;std::filesystem::remove(temp,e);throw;}
}
cv::Mat segment_edge_region(const cv::Mat &frame,const EdgeConfig &config) {
    return region_mask(edge_lab_image(frame),config);
}

EdgeResult detect_alignment_edge(const cv::Mat &frame,const EdgeConfig &config,std::optional<cv::Point2f> pick) {
    EdgeResult result;
    if(frame.empty()) return result;
    const float scale=std::min(1.f,640.f/std::max(frame.cols,frame.rows));
    const auto raw=edge_lab_image(frame);result.mask=region_mask(raw.clone(),config);
    cv::Mat edges;
    cv::Canny(result.mask,edges,50,150);
    // Reject artificial lines on the image boundary; genuine crossing edges remain.
    edges.rowRange(0,2).setTo(0);edges.rowRange(edges.rows-2,edges.rows).setTo(0);
    edges.colRange(0,2).setTo(0);edges.colRange(edges.cols-2,edges.cols).setTo(0);
    std::vector<cv::Vec4i> segments;
    const float minimum=raw.cols*config.min_length_percent/100.f;
    cv::HoughLinesP(edges,segments,1,pi/180,20,minimum,std::max(4.f,minimum*.15f));
    struct Group {cv::Point2f normal,point;std::vector<cv::Point2f> points;};
    std::vector<Group> groups;
    for(const auto &s:segments) {
        cv::Point2f a{float(s[0]),float(s[1])},b{float(s[2]),float(s[3])};
        const auto d=b-a;
        float length=cv::norm(d);if(length<minimum) continue;
        cv::Point2f n(-d.y/length,d.x/length),p=(a+b)*.5f;
        float left=0,right=0;cv::Vec3f difference{};
        for(int i=1;i<=9;++i) {
            auto q=a+d*(i/10.f);
            left+=sample_mask(result.mask,q+n*5);right+=sample_mask(result.mask,q-n*5);
            difference+=sample_lab(raw,q+n*5)-sample_lab(raw,q-n*5);
        }
        if(std::abs(left-right)<255*9*.6f || cv::norm(difference)<9*config.contrast) continue;
        if(left<right) n=-n;
        bool joined=false;
        for(auto &g:groups) if(std::abs(angle(g.normal,n))<4 && std::abs(dot(g.normal,p-g.point))<4) {
            g.points.push_back(a);g.points.push_back(b);joined=true;break;
        }
        if(!joined) groups.push_back({n,p,{a,b}});
    }
    for(const auto &g:groups) {
        cv::Vec4f fit;cv::fitLine(g.points,fit,cv::DIST_L2,0,.01,.01);
        cv::Point2f d(fit[0],fit[1]),p(fit[2],fit[3]),n(-d.y,d.x);
        if(dot(n,g.normal)<0) n=-n;
        float lo=1e9,hi=-1e9,residual=0;
        for(const auto &q:g.points) {float t=dot(q-p,d);lo=std::min(lo,t);hi=std::max(hi,t);residual=std::max(residual,std::abs(dot(q-p,n)));}
        if(residual>3 || hi-lo<minimum) continue;
        result.lines.push_back({p/scale,n,(p+d*lo)/scale,(p+d*hi)/scale,(hi-lo)/scale});
    }
    std::vector<std::pair<float,size_t>> scores;
    for(size_t i=0;i<result.lines.size();++i) {
        const auto &line=result.lines[i];float score=0;
        if(pick) {
            score=std::abs(dot(line.normal,*pick-line.point));
            if(score>30/scale) continue;
        } else if(result.lines.size()!=1) continue;
        scores.emplace_back(score,i);
    }
    std::sort(scores.begin(),scores.end());
    if(scores.empty() || (scores.size()>1 && scores[1].first-scores[0].first<8/scale)) return result;
    result.line=result.lines[scores[0].second];
    const auto &l=*result.line;
    result.offset=dot(l.normal,l.point-cv::Point2f(frame.cols*.5f,frame.rows*.5f));
    float turn=std::atan2(l.normal.y,l.normal.x)*180/pi;
    while(turn>90) turn-=180;
    while(turn<=-90) turn+=180;
    result.angle=turn;
    return result;
}

EdgeAlignmentUi::EdgeAlignmentUi(std::string path,bool running):path_(std::move(path)),running_(running) {
    try {load_edge_config(path_,config_);status_=config_.model?"Loaded full Lab model":"AUTO: sample target + background first";}
    catch(const std::exception &) {
        if(running_) throw;
        status_="Invalid file: defaults; SAVE to repair";dirty_=true;
    }
}
void EdgeAlignmentUi::process(const cv::Mat &frame) {
    if(selecting_) return;
    frame_=frame;result_={};
    if(running_) result_=detect_alignment_edge(frame_,config_,pick_);
    else result_.mask=segment_edge_region(frame_,config_);
}
bool EdgeAlignmentUi::touch(int x,int y,bool pressed) {
    using namespace calibration_controls;
    const bool down=pressed && !pressed_;pressed_=pressed;
    if(!pressed) {slider_=-1;return false;}
    const cv::Point p(x,y);
    if(down) {
        if(cv::Rect(536,8,94,44).contains(p)) return true;
        if(running_) {
            if(!frame_.empty() && cv::Rect(10,62,620,349).contains(p)) {
                pick_=cv::Point2f((x-10)*frame_.cols/620.f,(y-62)*frame_.rows/349.f);
                result_=detect_alignment_edge(frame_,config_,pick_);
            }
            return false;
        }
        if(cv::Rect(490,262,140,50).contains(p) && !more_) {
            if(selecting_) {
                selecting_=false;suggestion_.reset();target_seed_.reset();result_={};status_="Live preview";
            } else {more_=true;status_="Preview smoothing and saved thresholds";}
            return false;
        }
        if(cv::Rect(340,262,140,50).contains(p) && !more_) {
            if(selecting_ && suggestion_ && suggestion_->valid) {
                config_.model=suggestion_->lab;config_.tolerance=suggestion_->tolerance;
                dirty_=true;selecting_=false;suggestion_.reset();target_seed_.reset();result_={};status_="Applied. Check mask, then SAVE";
            } else if(!frame_.empty()) {selecting_=true;suggestion_.reset();target_seed_.reset();status_="1: Tap INSIDE the beige target";}
            else status_="Wait for a camera frame";
            return false;
        }
        if(more_ && cv::Rect(490,394,140,50).contains(p)) {more_=false;return false;}
        if(!running_) {
            if(cv::Rect(10,62,310,174).contains(p) && !frame_.empty()) {
                const auto selected=cv::Point((x-10)*frame_.cols/310,(y-62)*frame_.rows/174);
                if(selecting_) {
                    if(!target_seed_) {
                        target_seed_=selected;suggestion_.reset();status_="2: Tap grey BACKGROUND outside the block";
                    } else {
                        suggestion_=recommend_edge_lab(frame_,*target_seed_,selected);
                        if(suggestion_->valid && suggestion_->lab) {
                            auto proposed=config_;proposed.model=suggestion_->lab;proposed.tolerance=suggestion_->tolerance;
                            result_={};result_.mask=segment_edge_region(frame_,proposed);
                            status_="Check green target; USE full Lab model";
                        } else {
                            result_={};result_.mask=segment_edge_region(frame_,config_);
                            status_=suggestion_->message;
                        }
                    }
                }
            }
            if(!more_ && cv::Rect(340,394,290,50).contains(p)) {
                try {
                    if(selecting_) status_="Choose USE or CANCEL first";
                    else if(!config_.model) status_="AUTO: sample target + background first";
                    else {save_edge_config(path_,config_);dirty_=false;status_="Saved. Next ALIGN uses these thresholds";}
                }
                catch(const std::exception &) {status_="SAVE FAILED: check storage";}
            }
            if(more_ && cv::Rect(340,394,140,50).contains(p)) {
                try {load_edge_config(path_,config_);pick_.reset();dirty_=false;selecting_=false;suggestion_.reset();status_=config_.model?"Reloaded full Lab model":"Old file: AUTO sample both regions";}
                catch(const std::exception &) {status_="LOAD FAILED: keeping current settings";}
            }
        }
    }
    if(!running_ && !selecting_) {
        auto v=values(config_);bool changed=false;
        for(int row=0;row<(more_?2:1);++row) {
            const int i=more_?row+1:row,top=more_?66+row*80:76+row*88;
            const int minimum=i==0?1:i==3?5:i==4?1:0;
            const int step=down?step_at(p,top):0;
            if(down && rail_box(top).contains(p)) slider_=i;
            if(step || slider_==i) {
                v[i]=step?std::clamp(v[i]+step,minimum,maxima[i]):dragged_value(x,maxima[i],minimum);
                changed=true;
            }
        }
        if(changed) {
            config_.tolerance=v[0];config_.blur=v[1];config_.close=v[2];
            config_.min_length_percent=v[3];config_.contrast=v[4];dirty_=true;status_="Changed; each - / + step = 1";
            result_={};result_.mask=segment_edge_region(frame_,config_);
        }
    }
    return false;
}
cv::Mat EdgeAlignmentUi::draw() const {
    cv::Mat c(480,640,CV_8UC3,cv::Scalar(28,22,18));
    text(c,running_?"ALIGN / FIELD BOUNDARY":"EDGE / FULL Lab",10,31,.6);
    button(c,{536,8,94,44},"BACK");text(c,status_,10,53,.4);
    if(running_) {
        if(!frame_.empty()) {
            cv::Mat preview;cv::resize(frame_,preview,{620,349});
            auto map=[&](cv::Point2f p) {return cv::Point(int(p.x*620/frame_.cols),int(p.y*349/frame_.rows));};
            for(const auto &l:result_.lines) cv::line(preview,map(l.begin),map(l.end),{0,200,255},2,cv::LINE_AA);
            if(result_.line) cv::line(preview,map(result_.line->begin),map(result_.line->end),{0,255,0},4,cv::LINE_AA);
            cv::drawMarker(preview,{310,174},{255,255,255},cv::MARKER_CROSS,16,1);
            preview.copyTo(c(cv::Rect(10,62,620,349)));
        }
        std::ostringstream observation;
        if(result_.line && result_.offset && result_.angle)
            observation<<"LINE "<<std::fixed<<std::setprecision(1)<<*result_.offset<<"px  "<<*result_.angle<<"deg";
        else observation<<"NO UNIQUE EDGE / INVALID";
        text(c,observation.str(),10,439,.6);
        text(c,"Tap wanted edge. Thresholds: menu EDGE",10,467,.5);
        return c;
    }
    if(!frame_.empty()) {
        cv::Mat source=frame_;
        if(selecting_ && suggestion_) {source=frame_.clone();overlay_threshold_selection(source,*suggestion_);}
        cv::Mat overview;cv::resize(source,overview,{310,174});
        for(const auto &l:result_.lines) {
            auto map=[&](cv::Point2f p){return cv::Point(int(p.x*310/frame_.cols),int(p.y*174/frame_.rows));};
            cv::line(overview,map(l.begin),map(l.end),{0,200,255},1,cv::LINE_AA);
        }
        if(result_.line) {
            const auto &l=*result_.line;
            cv::line(overview,{int(l.begin.x*310/frame_.cols),int(l.begin.y*174/frame_.rows)},
                     {int(l.end.x*310/frame_.cols),int(l.end.y*174/frame_.rows)},{0,255,0},3,cv::LINE_AA);
        }
        overview.copyTo(c(cv::Rect(10,62,310,174)));
        if(selecting_ && target_seed_) {
            cv::drawMarker(c,{10+target_seed_->x*310/frame_.cols,62+target_seed_->y*174/frame_.rows},
                           {0,255,255},cv::MARKER_CROSS,14,2);
        }
        if(!result_.mask.empty()) {
            cv::Mat mask;cv::cvtColor(result_.mask,mask,cv::COLOR_GRAY2BGR);cv::resize(mask,mask,{310,174},0,0,cv::INTER_NEAREST);
            mask.copyTo(c(cv::Rect(10,267,310,174)));
        }
    }
    text(c,selecting_?"Green=target / Blue=background":"MASK: target WHITE, floor BLACK",10,255,.42);
    auto v=values(config_);
    if(selecting_ && suggestion_ && suggestion_->valid) v[0]=suggestion_->tolerance;
    for(int row=0;row<(more_?2:1);++row) {
        const int i=more_?row+1:row;
        calibration_controls::parameter(c,more_?66+row*80:76+row*88,labels[i],v[i],maxima[i]);
    }
    if(!more_) {
        const auto model=selecting_ && suggestion_ && suggestion_->valid?suggestion_->lab:config_.model;
        text(c,"Higher = wider color range",340,181,.44);
        if(model) {
            auto describe=[](cv::Vec3f v) {
                return std::to_string(cvRound(v[0]))+" / "+std::to_string(cvRound(v[1]))+" / "+std::to_string(cvRound(v[2]));
            };
            text(c,"TARGET L/a/b: "+describe(model->target),340,211,.4);
            text(c,"FLOOR  L/a/b: "+describe(model->background),340,238,.4);
        } else text(c,"AUTO: sample both regions",340,218,.46);
    }
    text(c,"Threshold preview",10,463,.46);
    if(more_) {
        text(c,"SMOOTH: reduce noise",340,284,.48);
        text(c,"CLOSE: fill small holes",340,316,.48);
        button(c,{340,394,140,50},"LOAD SAVED");button(c,{490,394,140,50},"DONE");
    } else {
        button(c,{340,262,140,50},selecting_ && suggestion_ && suggestion_->valid?"USE":"AUTO");
        button(c,{490,262,140,50},selecting_?"CANCEL":"MORE");
        text(c,"AUTO: target, then floor",340,344,.48);
        text(c,"SAVE, then open ALIGN",340,373,.48);
        button(c,{340,394,290,50},"SAVE");
    }
    text(c,dirty_?"UNSAVED":"READY",340,463,.46);
    return c;
}
