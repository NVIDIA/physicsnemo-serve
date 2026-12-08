#include "physicsnemo/workflow/v1/host.hpp"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using Json = nlohmann::json;
void check(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
template <typename F> void rejects(F&& function, const std::string& text) {
  try { function(); }
  catch (const std::exception& error) {
    check(std::string(error.what()).find(text) != std::string::npos,
          "unexpected rejection: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("expected rejection: " + text);
}
}

int main() {
  using physicsnemo::workflow::v1::WorkflowHost;
  auto root = std::filesystem::canonical(std::filesystem::temp_directory_path()) /
              "physicsnemo-workflow-host-contract";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root / "package");
  try {
    Json manifest{{"format_version",1},{"model",{{"name","identity"},{"version","1"}}},
      {"inputs",Json::array({{{"name","input"},{"dtype","float32"},{"shape",{4}}}})},
      {"outputs",Json::array({{{"name","output"},{"dtype","float32"},{"shape",{4}}}})},
      {"artifacts",Json::array({{{"backend","mock"},{"target","cpu"},{"precision","fp32"},{"path","identity.mock"}}})}};
    std::ofstream(root / "package/model.json") << manifest.dump();
    std::ofstream(root / "package/identity.mock") << "identity";
    const Json values = {0.0,1.0,-1.0,4.0};
    Json config{{"schema_version",1},{"adapter","tensor.v1"},
      {"models",{{"primary",{{"package_path",(root / "package").string()},
         {"backend","mock"},{"device","cpu"},{"device_index",0},
         {"self_test",{{"inputs",{{"input",values}}},{"expected_outputs",{{"output",values}}},{"rtol",0.0},{"atol",0.0}}}}}}},
      {"tensor_adapter",{{"model_alias","primary"},
        {"inputs",{{"input",{{"request_field","values"},{"codec","json-array-fp32"}}}}},
        {"outputs",{{"output",{{"response_field","values"},{"codec","json-array-fp32"}}}}}}}};
    WorkflowHost host(config.dump());
    auto schema_two = config;
    schema_two["schema_version"] = 2;
    try {
      WorkflowHost current(schema_two.dump());
      check(Json::parse(current.self_test()).at("status") == "passed",
            "schema2 host did not pass its authored model checks");
    } catch (const std::exception& error) {
      throw std::runtime_error("schema2 lifecycle configuration must be accepted: " + std::string(error.what()));
    }
    auto unknown_schema = config;
    unknown_schema["schema_version"] = 3;
    rejects([&] { WorkflowHost ignored(unknown_schema.dump()); }, "unsupported workflow host schema_version");
    Json request{{"request_id","case-1"},{"parameters",{{"values",values}}},
                 {"output_dir",(root / "outputs").string()},{"inputs",Json::object()}};
    rejects([&] { host.run(request.dump()); }, "self_test must pass");
    auto startup = Json::parse(host.self_test());
    check(startup.at("status") == "passed", "known-input startup self-test must execute and pass");
    check(startup.at("models").at(0).at("outputs").at(0).at("max_absolute_error") == 0,
          "startup did not compare expected output values");
    auto result = Json::parse(host.run(request.dump()));
    check(result.at("payload").at("values") == values, "tensor adapter changed identity output");
    check(result.at("metadata").at("session_load_count") == 1, "wrong session count");
    std::filesystem::remove(root / "package/model.json");
    check(Json::parse(host.run(request.dump())).at("payload").at("values") == values,
          "resident executor reloaded package per request");
    check(Json::parse(host.self_test()) == startup, "startup report was not retained");
    std::ofstream(root / "package/model.json") << manifest.dump();

    auto dotted_manifest = manifest;
    dotted_manifest["inputs"][0]["name"] = "encoder.input";
    dotted_manifest["inputs"].push_back({{"name","encoder.mask"},{"dtype","float32"},{"shape",{4}}});
    dotted_manifest["outputs"][0]["name"] = "decoder.output";
    dotted_manifest["outputs"].push_back({{"name","decoder.other"},{"dtype","float32"},{"shape",{4}}});
    std::ofstream(root / "package/model.json") << dotted_manifest.dump();
    auto dotted_config = config;
    auto& dotted_fixture = dotted_config["models"]["primary"]["self_test"];
    dotted_fixture["inputs"] = {{"encoder.input",values},{"encoder.mask",values}};
    dotted_fixture["expected_outputs"] = {{"decoder.output",values},{"decoder.other",values}};
    auto& dotted_mapping = dotted_config["tensor_adapter"];
    dotted_mapping["inputs"] = {
      {"encoder.input",{{"request_field","encoder.input"},{"codec","json-array-fp32"}}},
      {"encoder.mask",{{"request_field","encoder.mask"},{"codec","json-array-fp32"}}}};
    dotted_mapping["outputs"] = {
      {"decoder.output",{{"response_field","decoder.output"},{"codec","json-array-fp32"}}},
      {"decoder.other",{{"response_field","decoder.other"},{"codec","json-array-fp32"}}}};
    WorkflowHost two_inputs(dotted_config.dump());
    auto duplicate_field = dotted_config;
    duplicate_field["tensor_adapter"]["inputs"]["encoder.mask"]["request_field"] = "encoder.input";
    rejects([&] { WorkflowHost ignored(duplicate_field.dump()); }, "mapping fields must be unique");

    // The mock backend can execute one input and multiple identity outputs.
    dotted_manifest["inputs"].erase(1);
    std::ofstream(root / "package/model.json") << dotted_manifest.dump();
    dotted_fixture["inputs"].erase("encoder.mask");
    dotted_mapping["inputs"].erase("encoder.mask");
    auto dotted_raw_output = dotted_config;
    dotted_raw_output["tensor_adapter"]["outputs"]["decoder.output"]["codec"] = "raw-fp32-le";
    rejects([&] { WorkflowHost ignored(dotted_raw_output.dump()); }, "raw output tensor name must be a safe identifier");
    WorkflowHost dotted(dotted_config.dump());
    dotted.self_test();
    auto dotted_request = request;
    dotted_request["parameters"] = {{"encoder.input",values}};
    check(Json::parse(dotted.run(dotted_request.dump())).at("payload") == dotted_fixture.at("expected_outputs"),
          "dotted tensor fields must round-trip as literal JSON keys");
    std::ofstream(root / "package/model.json") << manifest.dump();

    rejects([&] { host.run(request.dump(), [] { return true; }); }, "cancelled");
    request["parameters"]["values"] = {1.0};
    rejects([&] { host.run(request.dump()); }, "element count");
    request["parameters"]["values"] = {1.0,2.0,true,4.0};
    rejects([&] { host.run(request.dump()); }, "numeric");
    request["parameters"]["values"] = values;
    request["parameters"]["extra"] = 1;
    rejects([&] { host.run(request.dump()); }, "mapping exactly");
    request["parameters"].erase("extra");
    std::string foreign_thread_error;
    std::thread foreign([&] {
      try { host.self_test(); }
      catch (const std::exception& error) { foreign_thread_error = error.what(); }
    });
    foreign.join();
    check(foreign_thread_error.find("owning thread") != std::string::npos,
          "host accepted another OS thread");

    auto bad = config;
    bad["models"]["primary"]["self_test"]["expected_outputs"]["output"][2] = 17;
    WorkflowHost mismatched(bad.dump());
    rejects([&] { mismatched.self_test(); }, "self_test output mismatch");
    rejects([&] { mismatched.run(request.dump()); }, "self_test must pass");
    bad = config;
    bad["models"]["primary"]["self_test"].erase("expected_outputs");
    rejects([&] { WorkflowHost ignored(bad.dump()); }, "authored known-input");
    bad = config;
    bad["tensor_adapter"]["model_alias"] = "other";
    rejects([&] { WorkflowHost ignored(bad.dump()); }, "unknown fixed model alias");
    bad = config;
    bad["models"]["primary"]["backend"] = "";
    rejects([&] { WorkflowHost ignored(bad.dump()); }, "explicit backend");
    bad = config;
    bad["limits"]["max_tensor_bytes"] = 8;
    rejects([&] { WorkflowHost ignored(bad.dump()); }, "max_tensor_bytes");
    bad = config;
    bad["tensor_adapter"]["inputs"]["input"]["codec"] = "python-pickle";
    rejects([&] { WorkflowHost ignored(bad.dump()); }, "unsupported tensor codec");
    bad = config;
    bad["limits"]["max_json_bytes"] = 1024;
    WorkflowHost bounded(bad.dump());
    bounded.self_test();
    rejects([&] { bounded.run(request.dump() + std::string(1024,' ')); }, "max_json_bytes");

    auto raw_config = config;
    raw_config["tensor_adapter"]["inputs"]["input"]["codec"] = "raw-fp32-le";
    raw_config["tensor_adapter"]["outputs"]["output"]["codec"] = "raw-fp32-le";
    WorkflowHost raw(raw_config.dump());
    raw.self_test();
    const auto binary = root / "input.f32";
    const std::vector<float> floats{0,1,-1,4};
    const auto write_raw = [&](const std::vector<float>& numbers) {
      std::ofstream out(binary,std::ios::binary);
      out.write(reinterpret_cast<const char*>(numbers.data()),numbers.size()*sizeof(float));
    };
    write_raw(floats);
    request["parameters"]["values"] = {{"artifact","features"},{"dtype","float32"},
      {"shape",{4}},{"byte_order","little"},{"layout","contiguous"},{"size_bytes",16}};
    request["inputs"]["features"] = binary.string();
    request["output_dir"] = (root / "raw-output").string();
    auto raw_result = Json::parse(raw.run(request.dump()));
    check(raw_result.at("artifacts").size() == 1 && raw_result.at("artifacts").at(0).at("path") == "output.f32",
          "raw output was not registered as a relative artifact");
    check(raw_result.at("payload").at("values").at("shape") == Json::array({4}),
          "raw output lost the model tensor shape");
    std::ifstream produced(root / "raw-output/output.f32",std::ios::binary);
    std::vector<float> roundtrip(4);
    produced.read(reinterpret_cast<char*>(roundtrip.data()),16);
    produced.close();
    check(roundtrip == floats, "raw tensor round trip changed values");
    rejects([&] { raw.run(request.dump()); }, "already exists");

    auto bad_raw = request;
    bad_raw["output_dir"] = (root / "rejected-raw-output").string();
    std::string raw_rejection_errors;
    const auto check_raw_rejection = [&](const std::string& expected) {
      try {
        const auto reply = raw.run_attempt(bad_raw.dump());
        check(reply.request_rejected && reply.text.find(expected) != std::string::npos,
              "unexpected reply: " + reply.text);
      } catch (const std::exception& error) {
        raw_rejection_errors += "\n" + expected + ": " + error.what();
      }
    };
    bad_raw["parameters"]["values"]["artifact"] = "unadmitted";
    check_raw_rejection("unknown admitted input");
    bad_raw["parameters"]["values"]["artifact"] = "features";
    write_raw({0,1,-1});
    check_raw_rejection("raw tensor file byte count differs");
    write_raw({0,1,-1,std::numeric_limits<float>::quiet_NaN()});
    check_raw_rejection("model input must be finite");
    check(raw_rejection_errors.empty(), "raw tensor request errors must return rejections:" + raw_rejection_errors);

    bad_raw["inputs"]["features"] = (root / "missing.f32").string();
    rejects([&] { raw.run_attempt(bad_raw.dump()); }, "admitted input/asset must be a regular file");
    write_raw(floats);
    auto valid_raw = request;
    valid_raw["output_dir"] = (root / "next-raw-output").string();
    const auto next_reply = raw.run_attempt(valid_raw.dump());
    check(!next_reply.request_rejected && Json::parse(next_reply.text).at("metadata").at("session_load_count") == 1,
          "resident session did not process the next valid raw request");

    auto multiple_manifest = manifest;
    multiple_manifest["outputs"] = Json::array({
      {{"name","a"},{"dtype","float32"},{"shape",{4}}},
      {{"name","b"},{"dtype","float32"},{"shape",{4}}}});
    std::ofstream(root / "package/model.json") << multiple_manifest.dump();
    auto multiple_config = raw_config;
    multiple_config["models"]["primary"]["self_test"]["expected_outputs"] = {{"a",values},{"b",values}};
    multiple_config["tensor_adapter"]["outputs"] = {
      {"a",{{"response_field","first"},{"codec","raw-fp32-le"}}},
      {"b",{{"response_field","second"},{"codec","raw-fp32-le"}}}};
    WorkflowHost multiple(multiple_config.dump());
    multiple.self_test();
    auto multiple_request = request;
    const auto multiple_root = root / "multiple-outputs";
    std::filesystem::create_directories(multiple_root);
    multiple_request["output_dir"] = multiple_root.string();
    std::ofstream(multiple_root / "b.f32") << "preserved output";
    rejects([&] { multiple.run(multiple_request.dump()); }, "already exists");
    check(!std::filesystem::exists(multiple_root / "a.f32"),
          "later raw output conflict left an earlier output behind");
    {
      std::ifstream previous(multiple_root / "b.f32");
      const std::string content{std::istreambuf_iterator<char>(previous),{}};
      check(content == "preserved output", "raw output conflict changed an existing file");
    }
    std::filesystem::remove(multiple_root / "b.f32");
    const auto multiple_result = Json::parse(multiple.run(multiple_request.dump()));
    check(multiple_result.at("artifacts").size() == 2 &&
          std::filesystem::file_size(multiple_root / "a.f32") == 16 &&
          std::filesystem::file_size(multiple_root / "b.f32") == 16,
          "request could not retry after removing only the original conflict");
    const auto linked_root = root / "multiple-linked-output";
    std::filesystem::create_directories(linked_root);
    std::filesystem::create_symlink(binary,linked_root / "b.f32");
    multiple_request["output_dir"] = linked_root.string();
    rejects([&] { multiple.run(multiple_request.dump()); }, "symlink");
    check(!std::filesystem::exists(linked_root / "a.f32"),
          "later raw output symlink left an earlier output behind");

    auto case_manifest = multiple_manifest;
    case_manifest["outputs"][1]["name"] = "A";
    std::ofstream(root / "package/model.json") << case_manifest.dump();
    auto case_config = multiple_config;
    case_config["models"]["primary"]["self_test"]["expected_outputs"] = {{"a",values},{"A",values}};
    auto& case_outputs = case_config["tensor_adapter"]["outputs"];
    case_outputs["A"] = case_outputs.at("b");
    case_outputs.erase("b");
    WorkflowHost case_outputs_host(case_config.dump());
    case_outputs_host.self_test();
    const auto case_root = root / "case-variant-outputs";
    std::filesystem::create_directories(case_root);
    multiple_request["output_dir"] = case_root.string();
    const auto probe = case_root / "case-probe";
    std::ofstream(probe) << "probe";
    const bool case_insensitive = std::filesystem::exists(case_root / "CASE-PROBE");
    check(std::filesystem::remove(probe), "could not remove the filesystem case probe");
    if (case_insensitive) {
      for (int attempt = 0; attempt < 2; ++attempt) {
        std::string rejection;
        try { case_outputs_host.run(multiple_request.dump()); }
        catch (const std::exception& error) { rejection = error.what(); }
        check(std::filesystem::is_empty(case_root), "case-only raw output collision left an output behind");
        check(rejection.find("raw output destinations must be distinct") != std::string::npos,
              "unexpected rejection of case-only raw output collision: " + rejection);
      }
    } else {
      const auto case_result = Json::parse(case_outputs_host.run(multiple_request.dump()));
      const auto& artifacts = case_result.at("artifacts");
      check(artifacts.size() == 2 && artifacts.at(0).at("path") == "a.f32" &&
            artifacts.at(1).at("path") == "A.f32",
            "case-distinct raw output artifacts were not both registered");
      const auto& payload = case_result.at("payload");
      check(payload.at("first").at("artifact") == "a.f32" && payload.at("second").at("artifact") == "A.f32",
            "case-distinct raw output descriptors referenced the wrong artifacts");
      for (const auto& artifact : artifacts) {
        const auto output_path = case_root / artifact.at("path").get<std::string>();
        std::ifstream output(output_path,std::ios::binary);
        std::vector<float> decoded(floats.size());
        const auto bytes = static_cast<std::streamsize>(decoded.size()*sizeof(float));
        check(bool(output.read(reinterpret_cast<char*>(decoded.data()),bytes)) && decoded == floats,
              "case-distinct raw output changed tensor values");
      }
    }
    std::ofstream(root / "package/model.json") << manifest.dump();

    request["output_dir"] = (root / "raw-output-2").string();
    request["parameters"]["values"]["artifact"] = "unadmitted";
    rejects([&] { raw.run(request.dump()); }, "unknown admitted input");
    request["parameters"]["values"]["artifact"] = "features";
    request["parameters"]["values"]["path"] = binary.string();
    rejects([&] { raw.run(request.dump()); }, "raw tensor descriptor");
    request["parameters"]["values"].erase("path");
    write_raw({1,2});
    rejects([&] { raw.run(request.dump()); }, "file byte count");
    write_raw({1,2,std::numeric_limits<float>::quiet_NaN(),4});
    rejects([&] { raw.run(request.dump()); }, "finite");
    write_raw(floats);
    std::filesystem::create_symlink(binary,root / "linked.f32");
    request["inputs"]["features"] = (root / "linked.f32").string();
    rejects([&] { raw.run(request.dump()); }, "symlink");
    request["inputs"]["features"] = binary.string();
    std::filesystem::create_directory_symlink(root,root / "linked-dir");
    request["output_dir"] = (root / "linked-dir/escape").string();
    rejects([&] { raw.run(request.dump()); }, "symlink");

    const std::string long_output_name(125,'a');
    manifest["outputs"][0]["name"] = long_output_name;
    std::ofstream(root / "package/model.json") << manifest.dump();
    auto oversized_raw_name = raw_config;
    oversized_raw_name["models"]["primary"]["self_test"]["expected_outputs"] = {{long_output_name,values}};
    oversized_raw_name["tensor_adapter"]["outputs"] = {
      {long_output_name,{{"response_field","values"},{"codec","raw-fp32-le"}}}};
    rejects([&] { WorkflowHost ignored(oversized_raw_name.dump()); }, "at most 124 characters");
    const std::string maximum_output_name(124,'a');
    manifest["outputs"][0]["name"] = maximum_output_name;
    std::ofstream(root / "package/model.json") << manifest.dump();
    auto maximum_raw_name = oversized_raw_name;
    maximum_raw_name["models"]["primary"]["self_test"]["expected_outputs"] = {{maximum_output_name,values}};
    maximum_raw_name["tensor_adapter"]["outputs"] = {
      {maximum_output_name,{{"response_field","values"},{"codec","raw-fp32-le"}}}};
    WorkflowHost longest(maximum_raw_name.dump());
    longest.self_test();
    request["output_dir"] = (root / "maximum-name-output").string();
    const auto maximum_result = Json::parse(longest.run(request.dump()));
    check(maximum_result.at("artifacts").at(0).at("name").get<std::string>().size() == 128,
          "maximum valid raw artifact name was not retained");
    manifest["outputs"][0]["name"] = "output";
    manifest["inputs"][0]["shape"] = {-1};
    std::ofstream(root / "package/model.json") << manifest.dump();
    rejects([&] { WorkflowHost ignored(config.dump()); }, "positive static");
    std::filesystem::remove_all(root);
    std::cout << "workflow host contracts passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::filesystem::remove_all(root);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
