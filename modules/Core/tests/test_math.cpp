// 数学约定：row-major 存储、四元数 x/y/z/w 顺序、主动变换、弧度单位。

#include <iostream>

#include <type_traits>

#include "pano/core/math.hpp"

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            std::cerr << __FILE__ << ':' << __LINE__                         \
                      << ": CHECK failed: " #condition << '\n';             \
            ++failures;                                                      \
        }                                                                    \
    } while (false)

using namespace pano;

void testRadiansCarryUnits() {
    const Radians quarter = Radians::fromDegrees(90.0);
    CHECK(std::abs(quarter.value() - 1.5707963267948966) < 1e-12);
    CHECK(std::abs(quarter.degrees() - 90.0) < 1e-12);
    // 类型区分了角度与弧度：90.0 不能隐式变成 Radians。
    static_assert(!std::is_convertible_v<double, Radians>);
}

void testMatrixIsRowMajor() {
    Matrix3 m;
    m.rows[0][0] = 1.0; m.rows[0][1] = 2.0; m.rows[0][2] = 3.0;
    m.rows[1][0] = 4.0; m.rows[1][1] = 5.0; m.rows[1][2] = 6.0;
    m.rows[2][0] = 7.0; m.rows[2][1] = 8.0; m.rows[2][2] = 9.0;

    // row-major：rows[r][c] 就是第 r 行第 c 列。取第一行乘以单位 x 向量，
    // 结果的三个分量应当是第一列 (1,4,7)。
    const Vector3 mapped = m.apply(Vector3{1.0, 0.0, 0.0});
    CHECK(mapped.nearlyEquals(Vector3{1.0, 4.0, 7.0}));

    const Matrix3 transposed = m.transposed();
    CHECK(transposed.rows[0][1] == 4.0);
    CHECK(transposed.rows[1][0] == 2.0);
}

void testMatrixCompositionOrder() {
    // outer.multiplied(inner) 表示先 inner 后 outer。
    const Matrix3 rotateZ =
        Quaternion::fromAxisAngle(Vector3{0, 0, 1}, Radians::fromDegrees(90))
            .toMatrix();
    const Matrix3 rotateX =
        Quaternion::fromAxisAngle(Vector3{1, 0, 0}, Radians::fromDegrees(90))
            .toMatrix();
    const Vector3 v{1.0, 0.0, 0.0};
    const Vector3 stepwise = rotateX.apply(rotateZ.apply(v));
    const Vector3 composed = rotateX.multiplied(rotateZ).apply(v);
    CHECK(stepwise.nearlyEquals(composed, 1e-12));
}

void testQuaternionComponentOrder() {
    // 绕 Z 轴 90°：轴分量落在 z 上，w 是 cos(45°)。
    // 如果分量顺序写成 w/x/y/z，这里会立刻暴露。
    const Quaternion q =
        Quaternion::fromAxisAngle(Vector3{0, 0, 1}, Radians::fromDegrees(90));
    CHECK(std::abs(q.x) < 1e-12);
    CHECK(std::abs(q.y) < 1e-12);
    CHECK(std::abs(q.z - 0.7071067811865476) < 1e-12);
    CHECK(std::abs(q.w - 0.7071067811865476) < 1e-12);
    CHECK(std::abs(q.norm() - 1.0) < 1e-12);
}

void testQuaternionRotatesActively() {
    // 主动变换：把点搬到新位置。绕 Z 轴 +90° 把 +X 搬到 +Y。
    // 若实现的是被动变换（坐标系旋转），结果会是 -Y。
    const Quaternion q =
        Quaternion::fromAxisAngle(Vector3{0, 0, 1}, Radians::fromDegrees(90));
    const Vector3 rotated = q.rotate(Vector3{1.0, 0.0, 0.0});
    CHECK(rotated.nearlyEquals(Vector3{0.0, 1.0, 0.0}, 1e-12));
}

void testQuaternionInverseAndComposition() {
    const Quaternion q =
        Quaternion::fromAxisAngle(Vector3{0.3, 0.5, 0.8}, Radians{0.7});
    const Vector3 v{1.0, -2.0, 3.0};
    const Vector3 roundTrip = q.conjugate().rotate(q.rotate(v));
    CHECK(roundTrip.nearlyEquals(v, 1e-12));

    const Quaternion a =
        Quaternion::fromAxisAngle(Vector3{0, 0, 1}, Radians::fromDegrees(30));
    const Quaternion b =
        Quaternion::fromAxisAngle(Vector3{1, 0, 0}, Radians::fromDegrees(45));
    // b.multiplied(a) 表示先 a 后 b，与逐步施加一致。
    CHECK(b.multiplied(a).rotate(v).nearlyEquals(b.rotate(a.rotate(v)), 1e-12));
}

void testVectorBasics() {
    const Vector3 x{1, 0, 0};
    const Vector3 y{0, 1, 0};
    const Vector3 z{0, 0, 1};
    // 右手系：x × y = z。
    CHECK(x.cross(y).nearlyEquals(z));
    CHECK(std::abs(x.dot(y)) < 1e-12);
    const Vector3 threeFourZero{3, 4, 0};
    CHECK(std::abs(threeFourZero.length() - 5.0) < 1e-12);
    // 零向量归一化返回零向量，而不是 NaN。
    const Vector3 zero{0, 0, 0};
    CHECK(zero.normalized().nearlyEquals(zero));
}

}  // namespace

int main() {
    testRadiansCarryUnits();
    testMatrixIsRowMajor();
    testMatrixCompositionOrder();
    testQuaternionComponentOrder();
    testQuaternionRotatesActively();
    testQuaternionInverseAndComposition();
    testVectorBasics();

    if (failures != 0) {
        std::cerr << failures << " math assertion(s) failed\n";
        return 1;
    }
    std::cout << "math conventions passed\n";
    return 0;
}
