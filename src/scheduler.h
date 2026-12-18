// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace moss
{
class GaussianNoise
{
public:
    explicit GaussianNoise(uint64_t seed);
    void fill(float* values, size_t count);

private:
    std::mt19937 generator_;
};

class MOSSImageScheduler
{
public:
    MOSSImageScheduler(int num_train_timesteps = 1000, float shift = 5.0f, float training_shift = 1.0f);

    bool set_timesteps(std::string& error, int num_inference_steps);
    void step(const float* model_output, size_t step_index, float* sample, size_t count) const;

    const std::vector<float>& sigmas() const;
    const std::vector<float>& timesteps() const;
    int num_train_timesteps() const;
    float shift() const;
    float training_shift() const;

private:
    int num_train_timesteps_ = 1000;
    float shift_ = 5.0f;
    float training_shift_ = 1.0f;
    std::vector<float> sigmas_;
    std::vector<float> timesteps_;
};

std::vector<float> flow_matching_sigmas(int steps, float shift, int num_train_timesteps = 1000,
    float training_shift = 1.0f);
void euler_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next);
}
