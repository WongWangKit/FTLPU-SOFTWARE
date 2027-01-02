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
    using Ports = ftlpu::compiler::schedule::HoldPageResources;
    const auto clock = Traffic::striped(150, 100, 32, 8, [](auto rows){return 2*rows;});
    require(clock.service==200 && clock.refill==136 && clock.exposed(0)==58,
            "credit-limited service");
    require(clock.exposed(64)==58 && clock.exposed(100)==94, "exposed receive tail");
    const auto small = Traffic::striped(80, 20, 32, 8, [](auto rows){return 40+rows;});
    require(small.refill==0 && small.exposed(80)==8, "entire page in FIFO");
    Ports ports{8, 4};
    ports.native=3;
    ports.use(0x1c, 55);
    ports.use(0x0c, 71);
    require(ports.receipt()==55, "fourth available stream, not first");
    ports.usePort(41, 8, false);
    require(ports.receipt()==55, "free queue cannot hide stream contention");
    ports.usePort(41, 8, true);
    require(ports.receipt()==63, "delay3 last superlane");
    ports.native |= 0xe0;
    require(!ports.receipt(), "insufficient native routes");
    require(!Ports{33, 1}.receipt() && !Ports{32, 0}.receipt(), "unsupported fabric");
    Ports wide{32, 8};
    wide.use(0xff000000u, 100);
    wide.native=0x00ffffffu;
    require(wide.receipt()==100, "top lane is a physical stream");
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
    require(Traffic::splitGain(800, 640, 240, 120)==280, "split exposes less service");
    require(Traffic::splitGain(800, 640, 520, 120)==0, "shared capture pays for split");
    require(Traffic::splitGain(200, 640, 240, 120)<0, "fast link retains common stop");
    require(Traffic::splitGain(200, 640, 100, 70)==30, "cap new overlap at service");
    require(Traffic::splitGain(800, 640, -1, 0)==0, "unproven prior release");
    const Pair opening{{1200, 500, 400, 20}, {600, 500, 400, 20}};
    Ports shared{8, 4}, independent{8, 4};
    shared.use(0xff, 850); // Before this the first receiver has no route.
    independent.usePort(180, 20, true);
    require(opening.openingGain(shared,independent,450,12,50)==150,
            "opening limited by delay3 scratch lifetime");
    independent.use(0x1f, 400);
    require(opening.openingGain(shared,independent,450,12,50)==0,
            "reverse stream pressure retains the shared stop on a tie");
    shared = Ports{8,4};
    require(*opening.openingGain(shared,independent,450,12,50)<0,
            "enough slack for both transfers");
    independent.native=0x1f;
    require(!opening.openingGain(shared,independent,450,12,50),
            "no independent receive route");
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
