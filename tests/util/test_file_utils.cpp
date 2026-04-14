#include <catch2/catch_test_macros.hpp>

#include "fgbs/core/file_utils.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace fgbs;

namespace {

std::filesystem::path make_temp_dir(char const* stem) {
    const auto unique = std::to_string(static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return std::filesystem::temp_directory_path() / build_string(stem, "_", unique);
}

}

TEST_CASE("File helpers support directory creation and line-based I/O", "[file][io]") {
    const auto root = make_temp_dir("fgbs_file_utils");
    const auto nested = root / "nested";

    auto create_directory_result = fgbs::create_directory(nested);
    REQUIRE(create_directory_result.ok());

    const auto lines_path = nested / "lines.txt";
    auto write_file_result = write_file(lines_path.string(), std::ios::out, [&](std::ofstream& file) {
        file << "alpha\n";
        file << "beta\n";
    });
    REQUIRE(write_file_result.ok());

    auto lines_result = get_file_lines(lines_path.string());
    REQUIRE(lines_result.ok());
    auto const& lines = lines_result.value();
    const std::vector<std::string> expected_lines{"alpha", "beta"};
    REQUIRE(lines == expected_lines);

    usize count = 0;
    auto read_result = for_each_file_line(lines_path.string(), [&](std::string const&) { ++count; });
    REQUIRE(read_result.ok());
    REQUIRE(count == 2);

    const auto string_path = nested / "string.txt";
    auto write_string_result = write_file(string_path.string(), std::ios::out, [&](std::string& text) { text = "hello"; });
    REQUIRE(write_string_result.ok());
    const std::vector<std::string> expected_text{"hello"};
    auto text_lines_result = get_file_lines(string_path.string());
    REQUIRE(text_lines_result.ok());
    REQUIRE(text_lines_result.value() == expected_text);

    const auto stream_path = nested / "stream.txt";
    auto write_stream_result = write_file(stream_path.string(), std::ios::out, [&](std::stringstream& ss) { ss << 3.25; });
    REQUIRE(write_stream_result.ok());
    auto stream_lines_result = get_file_lines(stream_path.string());
    REQUIRE(stream_lines_result.ok());
    REQUIRE_FALSE(stream_lines_result.value().empty());

    auto read_missing_result = get_file_lines((nested / "missing.txt").string());
    REQUIRE(!read_missing_result.ok());

    std::filesystem::remove_all(root);
}

TEST_CASE("Binary serialization round-trips vectors", "[file][serialize]") {
    const auto root = make_temp_dir("fgbs_serialize");
    auto create_directory_result = fgbs::create_directory(root);
    REQUIRE(create_directory_result.ok());

    const auto binary_path = root / "vec.bin";
    const std::vector<int> values{1, -2, 3, 42};

    auto serialize_result = serialize(binary_path.string(), values);
    REQUIRE(serialize_result.ok());
    auto deserialize_result = deserialize<int>(binary_path.string());
    REQUIRE(deserialize_result.ok());
    auto const& deserialized = deserialize_result.value();

    REQUIRE(deserialized == values);

    std::filesystem::remove_all(root);
}

TEST_CASE("Binary deserialization rejects misaligned byte sizes", "[file][serialize]") {
    const auto root = make_temp_dir("fgbs_deserialize_invalid");
    auto create_directory_result = fgbs::create_directory(root);
    REQUIRE(create_directory_result.ok());

    const auto binary_path = root / "bad.bin";
    {
        std::ofstream out(binary_path, std::ios::binary);
        const std::array<unsigned char, 3> bytes{{0x01, 0x02, 0x03}};
        out.write(reinterpret_cast<char const*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    auto deserialize_result = deserialize<int>(binary_path.string());
    REQUIRE(!deserialize_result.ok());

    std::filesystem::remove_all(root);
}
