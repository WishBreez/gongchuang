#pragma once
#include <string>
int run_home(const std::string &camera,const std::string &serial_port,int baud,
             int display_interval,bool no_display,bool no_key,
             const std::string &replay_dir,const std::string &trace_path);
