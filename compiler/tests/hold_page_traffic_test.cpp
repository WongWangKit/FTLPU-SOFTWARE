#include "ftlpu/compiler/Dialect/Schedule/Analysis/hold_page_traffic.hpp"

#include <cstdlib>
#include <iostream>

int main() {
    using Traffic = ftlpu::compiler::schedule::HoldPageTraffic;
    using Pair = ftlpu::compiler::schedule::HoldPagePair;
    auto require = [](bool condition, const char* msg) {
        if (!condition) {
            std::cerr << msg << '\n';
            std::exit(EXIT_FAILURE);
        }
    };
    // Symmetric, but independently backpressured stops. Count only exposed
    // service. Unused time before one stop cannot offset a later miss.
    const Pair pair{{1000, 600, 500, 50}, {550, 180, 100, 50}};
    require(pair.improves(610, 170, 410, 370), "bounded suffix fits");
    require(!pair.improves(610, 170, 340, 440), "second stop overrun");
    require(!pair.improves(410, 170, 310, 270), "no exposed cost");
    require(!pair.improves(610, 410, 500, 520), "second stop already late");
    require(pair.score(410,370) < pair.score(400,380), "margin tie break");
    const Pair saturated{{500, 610, 100, 60}, {400, 150, 80, 50}};
    require(!saturated.improves(300, 100, 200, 200), "wire-limited page");
    require(Traffic::prefill(512,320,1000,1200000)==136, "FIFO32");
    require(Traffic::prefill(256,320,1000,1200000)==68, "FIFO16");
    require(Traffic::prefill(64,64,800,100000)==32, "different target");
    require(Traffic::prefill(0,320,1000,1200000)==0, "no credits");
    require(Traffic::prefill(256,320,1000,0)==0, "invalid peak");
    require(Traffic::canAdvance(900,740,400,500,100,60), "exact margin");
    require(!Traffic::canAdvance(899,740,400,500,100,60), "insufficient guard");
    require(!Traffic::canAdvance(900,740,500,500,100,60), "no successor pressure");
    require(!Traffic::canAdvance(900,740,400,500,0,60), "empty FIFO");
}
