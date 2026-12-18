// SPDX-License-Identifier: Apache-2.0
#include "scheduler.h"

#include <algorithm>
#include <cmath>

namespace moss
{
namespace
{
std::vector<float> compute_grid(int count, int total, float shift)
{
    std::vector<float> result(static_cast<size_t>(count));
    const double lower = static_cast<double>(shift) / (static_cast<double>(total) + static_cast<double>(shift) - 1.0);
    for (int i = 0; i < count; ++i)
    {
        const double v = (count == 1)
            ? 1.0
            : 1.0 + (lower - 1.0) * (static_cast<double>(i) / static_cast<double>(count - 1));
        const double val = static_cast<double>(shift) * v / (1.0 + (static_cast<double>(shift) - 1.0) * v);
        result[static_cast<size_t>(i)] = static_cast<float>(val);
    }
    return result;
}
} // namespace

GaussianNoise::GaussianNoise(uint64_t seed)
    : generator_(static_cast<uint32_t>(seed))
{
}

void GaussianNoise::fill(float* values, size_t count)
{
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (size_t i = 0; i < count; ++i)
        values[i] = dist(generator_);
}

MOSSImageScheduler::MOSSImageScheduler(int num_train_timesteps, float shift, float training_shift)
    : num_train_timesteps_(num_train_timesteps)
    , shift_(shift)
    , training_shift_(training_shift)
{
}

bool MOSSImageScheduler::set_timesteps(std::string& error, int num_inference_steps)
{
    if (num_inference_steps < 1 || num_train_timesteps_ < 1 || shift_ <= 0.0f || training_shift_ <= 0.0f)
    {
        error = "scheduler steps, num_train_timesteps, shift, and training_shift must be positive";
        return false;
    }

    const std::vector<float> raw_sigmas = compute_grid(num_inference_steps, num_train_timesteps_, shift_);
    std::vector<float> training = compute_grid(num_train_timesteps_, num_train_timesteps_, training_shift_);
    std::reverse(training.begin(), training.end());

    std::vector<float> snapped;
    snapped.reserve(raw_sigmas.size());
    for (float s : raw_sigmas)
    {
        auto it = std::lower_bound(training.begin(), training.end(), s);
        size_t upper = static_cast<size_t>(it - training.begin());
        if (upper >= training.size())
            upper = training.size() - 1;
        const size_t lower = upper > 0 ? upper - 1 : 0;
        const float d_low = std::fabs(s - training[lower]);
        const float d_high = std::fabs(training[upper] - s);
        const size_t nearest = (d_low <= d_high) ? lower : upper;
        snapped.push_back(training[nearest]);
    }

    snapped.erase(std::unique(snapped.begin(), snapped.end()), snapped.end());

    timesteps_.resize(snapped.size());
    for (size_t i = 0; i < snapped.size(); ++i)
        timesteps_[i] = snapped[i] * static_cast<float>(num_train_timesteps_);

    sigmas_ = std::move(snapped);
    sigmas_.push_back(0.0f);
    return true;
}

void MOSSImageScheduler::step(const float* model_output, size_t step_index, float* sample, size_t count) const
{
    if (step_index + 1 >= sigmas_.size())
        return;
    euler_step(sample, model_output, count, sigmas_[step_index], sigmas_[step_index + 1]);
}

const std::vector<float>& MOSSImageScheduler::sigmas() const
{
    return sigmas_;
}

const std::vector<float>& MOSSImageScheduler::timesteps() const
{
    return timesteps_;
}

int MOSSImageScheduler::num_train_timesteps() const
{
    return num_train_timesteps_;
}

float MOSSImageScheduler::shift() const
{
    return shift_;
}

float MOSSImageScheduler::training_shift() const
{
    return training_shift_;
}

std::vector<float> flow_matching_sigmas(int steps, float shift, int num_train_timesteps, float training_shift)
{
    MOSSImageScheduler scheduler(num_train_timesteps, shift, training_shift);
    std::string error;
    if (!scheduler.set_timesteps(error, steps))
        return {};
    return scheduler.sigmas();
}

void euler_step(float* samples, const float* velocity, size_t count, float sigma, float sigma_next)
{
    const float dt = sigma_next - sigma;
    for (size_t i = 0; i < count; ++i)
        samples[i] += dt * velocity[i];
}
}
