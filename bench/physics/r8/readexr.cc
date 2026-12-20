// Read every RGB layer from Blender multilayer EXR without applying a view transform.
#include <ImfInputFile.h>
#include <ImfFrameBuffer.h>
#include <ImfChannelList.h>
#include <ImfHeader.h>
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
using namespace OPENEXR_IMF_NAMESPACE;
int main(int argc, char **argv) {
  for(int a=1; a<argc; ++a) {
    InputFile f(argv[a]);
    auto window=f.header().dataWindow();
    if(window.min.x || window.min.y) return 1;
    const int w=window.max.x+1, h=window.max.y+1;
    std::vector<float> data(w*h*3);
    const ChannelList &channels=f.header().channels();
    for(auto it=channels.begin();it!=channels.end();++it) {
      std::string layer=it.name();
      if(layer.size()<3) continue;
      char kind=layer.back();
      if(kind!='R' && kind!='X' && kind!='Z') continue;
      layer.resize(layer.size()-2);
      FrameBuffer fb;
      for(int i=0;i<(kind=='R'?3:1);++i)
        fb.insert(layer+"."+(i?"RGB"[i]:kind),Slice(FLOAT,reinterpret_cast<char*>(data.data()+i),3*sizeof(float),3*w*sizeof(float)));
      f.setFrameBuffer(fb);
      f.readPixels(0,h-1);
      std::ofstream out(std::string(argv[a])+"."+layer.substr(layer.find('.')+1)+".f32",std::ios::binary);
      out.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float));
      if(!out) return 2;
    }
  }
}
