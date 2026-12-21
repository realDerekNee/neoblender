// Blender may write one EXR part per pass. Read all named linear RGB passes.
#include <ImfMultiPartInputFile.h>
#include <ImfInputPart.h>
#include <ImfFrameBuffer.h>
#include <ImfChannelList.h>
#include <ImfHeader.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace OPENEXR_IMF_NAMESPACE;

int main(int argc, char **argv) {
    for (int file = 1; file < argc; ++file) {
        MultiPartInputFile exr(argv[file]);
        for (int n = 0; n < exr.parts(); ++n) {
            InputPart part(exr, n);
            const auto &header = part.header();
            const auto box = header.dataWindow();
            if (box.min.x || box.min.y || box.max.x != 58 || box.max.y != 68) return 1;
            const auto &channels = header.channels();
            for (auto p = channels.begin(); p != channels.end(); ++p) {
                std::string c = p.name();
                if (c.empty() || c.back() != 'R') continue;
                std::string prefix = c.substr(0, c.size()-1);
                std::string pass = prefix.empty() ? header.name() : prefix.substr(0,prefix.size()-1);
                if (file == 1) std::cout << "part " << n << " " << pass << "\n";
                if (pass.find("ViewLayer.") == 0) pass.erase(0,10);
                if (pass.find('/') != std::string::npos) return 2;
                FrameBuffer fb;
                std::vector<float> data(59*69*3);
                for (int i = 0; i < 3; ++i) {
                    const std::string channel = prefix + "RGB"[i];
                    if (!channels.findChannel(channel)) return 3;
                    fb.insert(channel, Slice(FLOAT, reinterpret_cast<char*>(data.data()+i),
                              3*sizeof(float), 3*59*sizeof(float)));
                }
                part.setFrameBuffer(fb);
                part.readPixels(0, 68);
                std::ofstream out(std::string(argv[file])+"."+pass+".f32",std::ios::binary);
                out.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(float));
                if (!out) return 4;
            }
        }
    }
}
