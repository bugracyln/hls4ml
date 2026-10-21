#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <exception>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

// For data collection
#include <errno.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "firmware/myproject.h"
#include "firmware/parameters.h"

#include <sycl/ext/altera/fpga_extensions.hpp>

#include "exception_handler.hpp"
// hls-fpga-machine-learning insert bram

#define CHECKPOINT 5000

template <class data_T> void read_input(std::string inp_name, std::string directory, size_t n_elems, data_T *inp_array) {
    std::ifstream inp_data(directory);
    if (inp_data.is_open()) {
        std::cout << "Reading " << inp_name << std::endl;
        std::string iline;
        if (!std::getline(inp_data, iline)) {
            std::cout << "Warning: file empty, default zero-initialised data will be used." << std::endl;
            for (size_t i = 0; i < n_elems; i++) {
                inp_array[i] = static_cast<data_T>(0);
            }
        }

        std::stringstream ssin(iline);
        std::string element;

        size_t i = 0;
        bool short_warn = false;
        for (; i < n_elems; i++) {
            if (std::getline(ssin, element, ','))
                inp_array[i] = static_cast<data_T>(std::stoi(element));
            else {
                if (!short_warn) {
                    short_warn = true;
                    std::cout << "Warning: input was shorter than expected; padding with zeros." << std::endl;
                }
                inp_array[i] = static_cast<data_T>(0);
            }
        }
        if (i == n_elems && std::getline(ssin, element, ',')) {
            std::cout << "Warning: maximum of " << n_elems
                      << " inputs reached, "
                         "remaining values will not be read."
                      << std::endl;
        } else {
            std::cout << "INFO: Successfully copied inputs from the file." << std::endl;
        }
    } else {
        std::cout << "Warning: file was not found, if this was unintentional "
                     "make sure you are calling the executable from the directory "
                     "of the input data, otherwise default zero-initialised data will be used."
                  << std::endl;
    }
}

int main(int argc, char **argv) {

#if FPGA_SIMULATOR
    auto selector = sycl::ext::altera::fpga_simulator_selector_v;
#elif FPGA_HARDWARE
    auto selector = sycl::ext::altera::fpga_selector_v;
#else // #if FPGA_EMULATOR
    auto selector = sycl::ext::altera::fpga_emulator_selector_v;
#endif

    sycl::queue q(selector, fpga_tools::exception_handler, sycl::property::queue::enable_profiling{});

    auto device = q.get_device();

    // make sure the device supports USM host allocations
    if (!device.has(sycl::aspect::usm_host_allocations)) {
        std::cerr << "This design must either target a board that supports USM "
                     "Host/Shared allocations, or IP Component Authoring. "
                  << std::endl;
        std::terminate();
    }

    std::cout << "Running on device: " << device.get_info<sycl::info::device::name>().c_str() << std::endl;

    // load input data from text file
    std::ifstream fin("tb_data/tb_input_features.dat");
    // load predictions from text file
    std::ifstream fpr("tb_data/tb_output_predictions.dat");

    // Create the tb_data folder
    if (mkdir("tb_data", 0755) != 0) {
        if (errno != EEXIST) {
            perror("mkdir");
            return 1;
        } else {
            std::cout << "Created the tb_data folder" << std::endl;
        }
    }

    // Create the log file
    std::string RESULTS_LOG = "tb_data/results.log";
    std::ofstream fout(RESULTS_LOG);

    if (!fout.is_open()) {
        perror("results.log");
        return 1;
    }

    // Set the iterations (number of repeated tests to be performed)
    const unsigned int num_iterations = 10;

#ifdef HOST_READS

    // hls-fpga-machine-learning create host mems

    volatile uint32_t *ttft_flag = sycl::malloc_shared<uint32_t>(1, q);
    if (ttft_flag == nullptr) {
        std::cerr << "ERROR: host allocation failed for output\n";
        fout.close();
        return 1;
    }

    volatile std::size_t *tx_counter = sycl::malloc_shared<std::size_t>(1, q);
    if (tx_counter == nullptr) {
        std::cerr << "ERROR: host allocation failed for output\n";
        fout.close();
        return 1;
    }

    // hls-fpga-machine-learning read inputs

    std::cout << "Performing " << num_iterations << " independent tests." << std::endl;

    std::chrono::high_resolution_clock::time_point first_token_time;
    double average_ts = 0;
    double average_ttft = 0;
    double average_tx = 0;
    double first_ts = 0;
    double first_ttft = 0;

    for (int iteration = 0; iteration < num_iterations; iteration++) {

        // Host side reset of ttft_flag and tx_counter for a new test run
        *ttft_flag = 0;
        *tx_counter = 0;

        // Start timer
        auto start = std::chrono::high_resolution_clock::now();

        // Create a new CPU thread to independently pool the TTFT
        std::thread ttft_thread([&]() {
            while (*ttft_flag == 0) {
                _mm_pause();
            }
            first_token_time = std::chrono::high_resolution_clock::now();
        });

        // hls-fpga-machine-learning launch kernels

        auto end = std::chrono::high_resolution_clock::now();
        ttft_thread.join();

        // Analyse and record data on the host side
        double ttft = std::chrono::duration<double, std::milli>(first_token_time - start).count();
        double total_time = std::chrono::duration<double>(end - start).count();
        double num_tokens = *tx_counter;
        double ts = num_tokens / total_time;
        average_ts = iteration > 0 ? ((average_ts * iteration + ts) / (iteration + 1)) : ts;
        average_ttft = iteration > 0 ? ((average_ttft * iteration + ttft) / (iteration + 1)) : ttft;
        average_tx = iteration > 0 ? ((average_tx * iteration + num_tokens) / (iteration + 1)) : num_tokens;
        std::cout << "Tx this run: " << num_tokens << std::endl;
        std::cout << "Current TTFT (ms): " << ttft << std::endl;
        std::cout << "Current Tokens/s: " << ts << std::endl;

        if (iteration == 0) {
            first_ts = ts;
            first_ttft = ttft;
        }

        // hls-fpga-machine-learning write out to file
    }

    std::cout << num_iterations << " iterations were performed." << std::endl;
    std::cout << "Average Tx was: " << average_tx << std::endl;
    std::cout << "Average TTFT (ms) was: " << average_ttft << std::endl;
    std::cout << "Average Tokens/s was: " << average_ts << std::endl;

    // Ignore the first ttft and t/s
    average_ttft = (average_ttft * num_iterations - first_ttft) / (num_iterations - 1);
    average_ts = (average_ts * num_iterations - first_ts) / (num_iterations - 1);
    std::cout << "Average TTFT (ms) after ignoring the first TTFT: " << average_ttft << std::endl;
    std::cout << "Average Tokens/s after ignoring the first Tokens/s: " << average_ts << std::endl;

    // hls-fpga-machine-learning free host mem

    fout.close();
    std::cout << "INFO: Saved inference results to file: " << RESULTS_LOG << std::endl;

    return 0;

#else
    std::string iline;
    std::string pline;

    if (fin.is_open() && fpr.is_open()) {
        std::vector<std::vector<float>> predictions;
        unsigned int iteration = 0;
        for (; std::getline(fin, iline) && std::getline(fpr, pline); iteration++) {
            if (iteration % CHECKPOINT == 0) {
                std::cout << "Processing input " << iteration << std::endl;
            }

            std::vector<float> in;
            std::vector<float> pr;
            float current;

            std::stringstream ssin(iline);
            while (ssin >> current) {
                in.push_back(current);
            }

            std::stringstream sspred(pline);
            while (sspred >> current) {
                pr.push_back(current);
            }

            // hls-fpga-machine-learning insert data

            q.single_task(Myproject{});

            // hls-fpga-machine-learning convert output

            std::copy(pr.cbegin(), pr.cend(), predictions.back().begin());

            //for (auto outval : outputs) {
            //    fout << outval << " ";
            //}
            //fout << std::endl;

            if (iteration % CHECKPOINT == 0) {
                std::cout << "Predictions" << std::endl;
                // hls-fpga-machine-learning insert predictions
                for (auto predval : pr) {
                    std::cout << predval << " ";
                }
                std::cout << std::endl;
                std::cout << "Quantized predictions" << std::endl;
                // hls-fpga-machine-learning insert quantized
                
                //for (auto outval : outputs) {
                //    std::cout << outval << " ";
                //}
                //std::cout << std::endl;
            }
        }
        fin.close();
        fpr.close();
    } else {
        std::cout << "INFO: Unable to open input/predictions file, using default input with " << num_iterations
                  << " invocations." << std::endl;

        // hls-fpga-machine-learning insert top-level-function
        for (int iteration = 0; iteration < num_iterations; iteration++) {
            // hls-fpga-machine-learning insert zero

            q.single_task(Myproject{});

            // hls-fpga-machine-learning convert output

            /*
            for (auto outval : outputs) {
                std::cout << outval << " ";
            }
            std::cout << std::endl;

            for (auto outval : outputs) {
                fout << outval << " ";
            }
            fout << std::endl;
            */
        }
    }
    q.wait();

    fout.close();
    std::cout << "INFO: Saved inference results to file: " << RESULTS_LOG << std::endl;

    return 0;
#endif
}
