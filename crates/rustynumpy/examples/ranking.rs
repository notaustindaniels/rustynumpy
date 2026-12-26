// Sorts by several keys, and finds the best. In Python:
//
//     import numpy as np
//
//     department = np.array(["ops", "dev", "dev", "ops", "dev"])
//     salary = np.array([50, 80, 80, 65, 95])
//     name = np.array(["Eve", "Bob", "Al", "Dan", "Cat"])
//     order = np.lexsort((name, -salary, department))
//     for i in order:
//         print(department[i], salary[i], name[i])
//     rank = np.empty_like(order)
//     rank[order] = np.arange(order.size)
//     print(rank)
//     best = np.argpartition(-salary, 2)[:2]
//     print(np.sort(salary[best]))
//
//     grades = np.array([[3, 1, 2], [9, 7, 8]])
//     order = np.argsort(grades, axis=1)[:, ::-1]
//     print(np.take_along_axis(grades, order, axis=1))
//     print(np.sort(grades, axis=None), np.searchsorted([1, 3, 5], [3, 4], side="right"))

use np::Side;
use rustynumpy as np;
use rustynumpy::prelude::*;

fn main() -> np::Result<()> {
    let department = np::array(["ops", "dev", "dev", "ops", "dev"]);
    let salary = np::array([50, 80, 80, 65, 95]);
    let name = np::array(["Eve", "Bob", "Al", "Dan", "Cat"]);
    let order = np::lexsort((&name, -&salary, &department), ())?;
    for i in &order {
        println!(
            "{} {} {}",
            department.get(&i)?,
            salary.get(&i)?,
            name.get(&i)?
        );
    }
    let mut rank = np::empty_like(&order, ())?;
    rank.set(&order, np::arange(order.size())?)?;
    println!("{rank}");
    let best = np::argpartition(-&salary, 2, ())?.get(..2)?;
    println!("{}", np::sort(salary.get(best)?, ())?);

    let grades = np::array([[3, 1, 2], [9, 7, 8]]);
    let order = grades.argsort(1)?.get(s![:, ::-1])?;
    println!("{}", np::take_along_axis(&grades, order, 1)?);
    let places = np::searchsorted([1, 3, 5], [3, 4], Side::Right)?;
    println!("{} {places}", np::sort(grades.ravel()?, ())?);
    Ok(())
}
