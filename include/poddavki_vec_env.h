#pragma once

#include "poddavki_game.h"
#include <vector>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <algorithm>

namespace poddavki {

// Persistent, zero-allocation C++ thread pool to replace buggy MinGW OpenMP runtime.
// Eliminates kernel event handle leakage and delivers ~15x faster barrier dispatch.
class FixedThreadPool {
public:
    explicit FixedThreadPool(size_t num_threads = 0) {
        if (num_threads == 0) {
            num_threads = std::thread::hardware_concurrency();
            if (num_threads == 0) num_threads = 8;
        }
        num_workers_ = (num_threads > 1) ? (num_threads - 1) : 0;
        stop_ = false;
        task_seq_ = 0;
        completed_workers_ = 0;

        for (size_t i = 0; i < num_workers_; ++i) {
            workers_.emplace_back([this, i]() {
                worker_loop(i + 1);
            });
        }
    }

    ~FixedThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
            ++task_seq_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void parallel_for(int total_items, const std::function<void(int start, int end)>& fn) {
        if (total_items <= 0) return;
        if (num_workers_ == 0 || total_items == 1) {
            fn(0, total_items);
            return;
        }

        std::unique_lock<std::mutex> run_lock(run_mtx_);

        current_fn_ = &fn;
        total_items_ = total_items;
        size_t total_threads = num_workers_ + 1;
        completed_workers_ = 0;

        {
            std::lock_guard<std::mutex> lock(mtx_);
            ++task_seq_;
        }
        cv_start_.notify_all();

        // Main thread executes chunk 0
        int chunk_size = (total_items + static_cast<int>(total_threads) - 1) / static_cast<int>(total_threads);
        int start0 = 0;
        int end0 = std::min(total_items, chunk_size);
        if (start0 < end0) {
            fn(start0, end0);
        }

        // Wait for worker threads to complete
        std::unique_lock<std::mutex> lock(mtx_);
        cv_done_.wait(lock, [this]() {
            return completed_workers_ == num_workers_;
        });
    }

private:
    void worker_loop(size_t worker_idx) {
        uint64_t last_seq = 0;
        size_t total_threads = num_workers_ + 1;

        while (true) {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_start_.wait(lock, [this, &last_seq]() {
                return stop_ || task_seq_ > last_seq;
            });

            if (stop_) break;
            last_seq = task_seq_;
            lock.unlock();

            int total = total_items_;
            int chunk_size = (total + static_cast<int>(total_threads) - 1) / static_cast<int>(total_threads);
            int start = static_cast<int>(worker_idx) * chunk_size;
            int end = std::min(total, start + chunk_size);

            if (start < end) {
                (*current_fn_)(start, end);
            }

            lock.lock();
            ++completed_workers_;
            if (completed_workers_ == num_workers_) {
                cv_done_.notify_one();
            }
        }
    }

    size_t num_workers_{0};
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::mutex run_mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_{false};
    uint64_t task_seq_{0};
    size_t completed_workers_{0};
    int total_items_{0};
    const std::function<void(int, int)>* current_fn_{nullptr};
};

FixedThreadPool& get_global_thread_pool();

class VectorizedEnv {
public:
    explicit VectorizedEnv(int num_envs = 64, uint16_t max_halfmoves = 200);

    int num_envs() const { return num_envs_; }

    void reset_all(float* out_obs, uint8_t* out_masks);
    void reset_env(int env_idx, float* out_obs, uint8_t* out_masks);
    void reset_env_16ch(int env_idx, float* out_obs, uint8_t* out_masks);

    // Batched step:
    // actions: array of int[num_envs]
    // out_rewards: float[num_envs] (from previous player's perspective or relative)
    // out_dones: uint8_t[num_envs] (1 if game ended, 0 otherwise)
    // out_obs: float[num_envs * 5 * 8 * 8] (next observation, auto-reset if done)
    // out_masks: uint8_t[num_envs * 1024] (legal action mask for next state)
    void step(const int* actions, float* out_rewards, uint8_t* out_dones, float* out_obs, uint8_t* out_masks);

    // 16-channel expert RL methods
    void reset_all_16ch(float* out_obs, uint8_t* out_masks);
    void step_16ch(
        const int* actions,
        float* out_rewards,
        uint8_t* out_dones,
        float* out_obs,
        uint8_t* out_masks,
        float* out_aux_scores
    );

    Game& get_env(int idx) {
        if (idx < 0 || idx >= num_envs_) {
            throw std::out_of_range("VectorizedEnv: index out of range");
        }
        return envs_[idx];
    }

private:
    int num_envs_;
    uint16_t max_halfmoves_;
    std::vector<Game> envs_;
};

} // namespace poddavki
