// Native RRT-Connect, CAPT and the generated Autolife SIMD kernel.
#include "robot/autolife.hh"
#include <array>
#include <chrono>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vamp/planning/rrtc.hh>

namespace py = pybind11;
using Model = vamp::robots::Autolife;
constexpr auto width = vamp::FloatVectorWidth;
using Environment = vamp::collision::Environment<vamp::FloatVector<width>>;
using State = Model::ConfigurationArray;
using Q = Model::Configuration;
using Cloud = py::array_t<float, py::array::c_style | py::array::forcecast>;

// Twelve revolute joints from base yaw through the left wrist. The URDF
// origins (including intervening fixed transforms) are supplied by Python.
struct Carry {
  using V = vamp::FloatVector<width>;
  using Vec3 = std::array<V, 3>;
  using Origin = std::array<std::array<float, 4>, 3>;
  std::array<Origin, 12> origins;
  std::array<float, 12> signs;
  std::array<float, 3> tcp;
  float min_cos, radius;

  bool valid(const Environment &env,
             const Model::ConfigurationBlock<width> &q) const {
    Vec3 p{tcp[0], tcp[1], tcp[2]}, up{0.f, -1.f, 0.f};
    // Propagate the grasp centre and cup axis back to the world, eight
    // configurations at a time. All revolute axes in this chain are +/-Z.
    for (int j = 11; j >= 0; --j) {
      V angle = q[j + 2] * signs[j];
      V c = cos(angle), s = sin(angle);
      auto rotate = [&](Vec3 v) {
        V x = c * v[0] - s * v[1], y = s * v[0] + c * v[1];
        Vec3 result;
        for (int k = 0; k < 3; ++k) {
          auto &row = origins[j][k];
          result[k] = x * row[0] + y * row[1] + v[2] * row[2];
        }
        return result;
      };
      up = rotate(up);
      p = rotate(p);
      for (int k = 0; k < 3; ++k)
        p[k] = p[k] + origins[j][k][3];
    }
    if (!(up[2] < V(min_cos)).test_zero())
      return false;
    p[0] = p[0] + q[0];
    p[1] = p[1] + q[1];
    for (float offset : {0.f, radius}) {
      if (vamp::sphere_environment_in_collision(
              env, p[0] + offset * up[0], p[1] + offset * up[1],
              p[2] + offset * up[2], V(radius)))
        return false;
    }
    return true;
  }
};

// VAMP passes the environment by const reference through validate_motion.
struct Scene : Environment {
  std::optional<Carry> carry;
  bool accepts(const Model::ConfigurationBlock<width> &q) const {
    return !carry || carry->valid(*this, q);
  }
};

struct Robot : Model {
  static inline thread_local size_t batches = 0, task_rejections = 0;
  using Block = ConfigurationBlock<width>;
  static inline thread_local std::vector<Block> *recording = nullptr;
  template <size_t N>
  static bool fkcc(const Environment &env,
                   const ConfigurationBlock<N> &q) noexcept {
    ++batches;
    if (recording && recording->size() < 65536)
      recording->push_back(q);
    if (!static_cast<const Scene &>(env).accepts(q)) {
      ++task_rejections;
      return false;
    }
    return Model::fkcc<N>(env, q);
  }
  // We never register VAMP attachments. Avoid compiling a second FK kernel.
  template <size_t N>
  static bool fkcc_attach(const Environment &,
                          const ConfigurationBlock<N> &) noexcept {
    return false;
  }
};

// Sample in a bounded task workspace. A zero-width interval freezes a DOF.
// Mixing in local samples helps retract from deep shelves before changing
// height.
struct Sampler : vamp::rng::RNG<Robot> {
  State lo, hi, a, b;
  unsigned seed;
  Sampler(State lo, State hi, State a, State b, unsigned seed)
      : lo(lo), hi(hi), a(a), b(b), seed(seed) {
    reset();
  }
  void reset() noexcept override { dist.rng.seed(seed); }
  Q next() noexcept override {
    const auto &center = dist.uniform_01() < 0.5f ? a : b;
    float scale =
        dist.uniform_01() < 0.75f ? dist.uniform_real(0.08f, 0.45f) : 1.f;
    alignas(32) State x;
    for (size_t i = 0; i < x.size(); ++i) {
      float delta = scale * (hi[i] - lo[i]);
      x[i] = dist.uniform_real(std::max(lo[i], center[i] - delta),
                               std::min(hi[i], center[i] + delta));
    }
    // Keep sagittal trunk lean bounded: ankle - knee + waist pitch.
    x[4] = 2.f * x[3];
    x[5] = x[3] + dist.uniform_real(0.f, 0.45f);
    return Q(x);
  }
};

class World {
  Scene env;

public:
  World() { env.pointclouds.reserve(2); }

  void unload() { env.carry.reset(); }
  void carry(const std::array<Carry::Origin, 12> &origins,
             const std::array<float, 12> &signs,
             const std::array<float, 3> &tcp, float tilt_rad, float radius) {
    if (!(tilt_rad > 0 && tilt_rad < 1.571f && radius >= Model::min_radius &&
          radius <= Model::max_radius))
      throw std::invalid_argument("invalid carry constraints");
    env.carry = Carry{origins, signs, tcp, std::cos(tilt_rad), radius};
  }

  py::tuple replay(Cloud blocks) const {
    auto x = blocks.unchecked<3>();
    if (x.shape(1) != Model::dimension || x.shape(2) != width)
      throw std::invalid_argument("expected (batches,24,8)");
    py::array_t<bool> result(x.shape(0));
    auto valid = result.mutable_unchecked<1>();
    auto t0 = std::chrono::steady_clock::now();
    for (py::ssize_t i = 0; i < x.shape(0); ++i) {
      Robot::Block q(&x(i, 0, 0), false);
      valid(i) = env.accepts(q) && Model::fkcc<width>(env, q);
    }
    auto dt = std::chrono::steady_clock::now() - t0;
    return py::make_tuple(
        result,
        std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count());
  }

  void cloud(Cloud points, float radius, bool dynamic) {
    auto p = points.unchecked<2>();
    if (p.shape(1) != 3 || !p.shape(0) || !(radius > 0))
      throw std::invalid_argument(
          "expected nonempty (N,3) cloud and positive radius");
    std::vector<vamp::collision::Point> data;
    data.reserve(p.shape(0));
    for (py::ssize_t i = 0; i < p.shape(0); ++i) {
      if (!std::isfinite(p(i, 0) + p(i, 1) + p(i, 2)))
        throw std::invalid_argument("nonfinite cloud");
      data.push_back({p(i, 0), p(i, 1), p(i, 2)});
    }
    if (dynamic && env.pointclouds.empty())
      throw std::invalid_argument("load static cloud first");
    while (env.pointclouds.size() > size_t(dynamic))
      env.pointclouds.pop_back();
    env.pointclouds.emplace_back(data, Model::min_radius, Model::max_radius,
                                 radius);
  }
  bool edge(State a, State b) const {
    return vamp::planning::validate_motion<Robot, width, 96>(Q(a), Q(b), env);
  }
  py::dict solve(State a, State b, State lo, State hi, unsigned seed,
                 size_t budget, bool trace) const {
    if (budget < 1 || budget > 5000000)
      throw std::invalid_argument("invalid iteration budget");
    for (size_t i = 0; i < a.size(); ++i)
      if (!(lo[i] <= a[i] && a[i] <= hi[i] && lo[i] <= b[i] && b[i] <= hi[i]))
        throw std::invalid_argument("endpoint outside sampling bounds");
    vamp::planning::RRTCSettings settings;
    settings.range = 0.45f;
    settings.max_iterations = budget;
    settings.max_samples = std::min<size_t>(budget * 3 + 64, 500000);
    settings.dynamic_domain = false;
    auto rng = std::make_shared<Sampler>(lo, hi, a, b, seed);
    Robot::batches = Robot::task_rejections = 0;
    std::vector<Robot::Block> blocks;
    if (trace)
      Robot::recording = &blocks;
    auto r = vamp::planning::RRTC<Robot, width, 64>::solve(Q(a), Q(b), env,
                                                           settings, rng);
    Robot::recording = nullptr;
    std::vector<State> path;
    for (const auto &q : r.path) {
      alignas(32) State s;
      q.to_array(s.data());
      path.push_back(s);
    }
    py::dict out;
    if (trace) {
      py::array_t<float> x({blocks.size(), Model::dimension, width});
      for (size_t i = 0; i < blocks.size(); ++i)
        blocks[i].to_array_unaligned(x.mutable_data(i, 0, 0));
      out["blocks"] = x;
    }
    out["path"] = path;
    out["simd_batches"] = Robot::batches;
    out["carry_rejections"] = Robot::task_rejections;
    out["solve_ns"] = r.nanoseconds;
    out["iterations"] = std::min(r.iterations, budget);
    out["tree_sizes"] = r.size;
    return out;
  }
};

PYBIND11_MODULE(_vamp, m) {
  m.attr("names") = Model::joint_names;
  m.attr("width") = width;
  m.attr("lower") = Model::s_a;
  m.attr("span") = Model::s_m;
  py::class_<World>(m, "World")
      .def(py::init<>())
      .def("cloud", &World::cloud)
      .def("carry", &World::carry)
      .def("unload", &World::unload)
      .def("edge", &World::edge)
      .def("replay", &World::replay)
      .def("solve", &World::solve, py::arg("a"), py::arg("b"), py::arg("lo"),
           py::arg("hi"), py::arg("seed"), py::arg("budget"),
           py::arg("trace") = false);
}
