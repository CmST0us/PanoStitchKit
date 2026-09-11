#include "pano/contracts/column_compensation.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace pano {
namespace {

Status factorError(std::string what) {
    return makeError(domain::contracts, ErrorCode::invalidArgument,
                     std::move(what));
}

Status checkRow(std::span<const float> row, std::size_t expected,
                const char* what) {
    if (row.size() != expected) {
        return makeError(domain::contracts, ErrorCode::invalidArgument,
                         std::string("逐列补偿表 ") + what + " 的长度不符")
            .with("expected", std::to_string(expected))
            .with("actual", std::to_string(row.size()));
    }
    // 非有限值会以"某一列整体变黑或过曝"的形式出现，而不是报错。
    for (const float value : row) {
        if (!std::isfinite(value)) {
            return makeError(domain::contracts, ErrorCode::invalidFormat,
                             std::string("逐列补偿表 ") + what + " 含非有限值");
        }
    }
    return success();
}

Status checkFactors(const ColumnFactors& factors, std::size_t expected,
                    const char* what) {
    if (Status ok = checkRow(factors.luma, expected, (std::string(what) + ".luma").c_str());
        !ok) {
        return ok;
    }
    if (Status ok = checkRow(factors.chromaRed, expected,
                             (std::string(what) + ".chromaRed").c_str());
        !ok) {
        return ok;
    }
    return checkRow(factors.chromaBlue, expected,
                    (std::string(what) + ".chromaBlue").c_str());
}

}  // namespace

std::size_t ColumnCompensationView::alphaWidth() const noexcept {
    return std::max<std::size_t>(1U, static_cast<std::size_t>(
                                         extAlphaHeight > 0 ? extAlphaHeight : 0));
}

std::size_t ColumnCompensationView::edgeAlphaWidth() const noexcept {
    return std::max<std::size_t>(
        1U, static_cast<std::size_t>(edgeExtAlphaHeight > 0 ? edgeExtAlphaHeight
                                                           : 0));
}

std::size_t ColumnCompensationView::edgeFactorWidth() const noexcept {
    return hasEdge() ? factorWidth : 1U;
}

Status ColumnCompensationView::validate() const {
    if (factorWidth == 0) return factorError("逐列补偿的因子宽度为零");
    if (extAlphaHeight < 0 || edgeExtAlphaHeight < 0) {
        return factorError("逐列补偿的 alpha 高度为负");
    }
    if (Status ok = checkFactors(master, factorWidth, "master"); !ok) return ok;
    if (Status ok = checkFactors(slave, factorWidth, "slave"); !ok) return ok;
    if (hasAlpha()) {
        const std::size_t width = alphaWidth();
        if (Status ok = checkRow(alphas.master, width, "alpha.master"); !ok) return ok;
        if (Status ok = checkRow(alphas.slave, width, "alpha.slave"); !ok) return ok;
    }
    // meanGray 是可选的：给了就得对，没给就当占位。
    if (!meanGray.master.empty() || !meanGray.slave.empty()) {
        if (Status ok = checkRow(meanGray.master, factorWidth, "meanGray.master");
            !ok) {
            return ok;
        }
        if (Status ok = checkRow(meanGray.slave, factorWidth, "meanGray.slave");
            !ok) {
            return ok;
        }
    }
    if (hasEdge()) {
        if (Status ok = checkFactors(edgeMaster, factorWidth, "edgeMaster"); !ok) {
            return ok;
        }
        if (Status ok = checkFactors(edgeSlave, factorWidth, "edgeSlave"); !ok) {
            return ok;
        }
        const std::size_t width = edgeAlphaWidth();
        if (Status ok = checkRow(edgeAlphas.master, width, "edgeAlpha.master");
            !ok) {
            return ok;
        }
        if (Status ok = checkRow(edgeAlphas.slave, width, "edgeAlpha.slave"); !ok) {
            return ok;
        }
    }
    return success();
}

}  // namespace pano
